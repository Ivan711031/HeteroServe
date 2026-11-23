"""SB 路由器（docs/router.md）：先依 LP 的比例 x[卡型][輸入長度格點] 選卡型，再在同型的 replica 間用 power-of-two-choices。

Ray Serve 2.60 的自訂路由器（alpha API）。用法：

    from ray.serve.config import RequestRouterConfig
    LLMDeployment.options(request_router_config=RequestRouterConfig(
        request_router_class="serving.hetero_router.HeteroRouter",
        request_router_kwargs={"fractions": {"rtx5060": [...], "rtx4090": [...]},
                               "in_grid": [128, 512, 1024, 2048, 3072]}))

- 每個 replica 要實作 `record_replica_metadata()`，回傳 {"gpu": 卡型名稱}（卡型名稱要跟 fractions 的 key 一樣）。
- 輸入長度從請求參數取：dict 的 "in_len" 或 "prompt"、或物件的 prompt / messages 屬性（見 in_len_of）。
- 輸入長度對應到最近的格點（線性距離，同 analysis/estimate.py 的 D6）。
- 回傳兩層候選：第一層是選中卡型的兩個 replica，第二層是任意兩個（第一層都拒絕時才用，例如 replica 已滿）。
  拿不到輸入長度、或這個格點沒有任何卡型分到流量時，退回一般的 power-of-two-choices。
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, List, Optional

from ray.serve.request_router import PendingRequest, RequestRouter, RunningReplica

CHARS_PER_TOKEN = 4  # ponytail: 文字長度 / 4 估 token 數；要準的話改用模型的 tokenizer


def in_len_of(arg: Any) -> Optional[int]:
    """從一個請求參數估計輸入 token 數；認不得就回傳 None。"""
    if isinstance(arg, dict):
        if isinstance(arg.get("in_len"), int):
            return arg["in_len"]
        prompt, messages = arg.get("prompt"), arg.get("messages")
    else:
        prompt, messages = getattr(arg, "prompt", None), getattr(arg, "messages", None)
    if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
        return len(prompt)  # token id
    if isinstance(prompt, str):
        return max(1, len(prompt) // CHARS_PER_TOKEN)
    if isinstance(messages, list):
        text = "".join(str(m.get("content", "") if isinstance(m, dict) else getattr(m, "content", ""))
                       for m in messages)
        return max(1, len(text) // CHARS_PER_TOKEN)
    return None


def nearest_index(v: int, grid: List[int]) -> int:
    return min(range(len(grid)), key=lambda k: abs(v - grid[k]))


class HeteroRouter(RequestRouter):
    # 不能加 FIFOMixin：它會把為請求 X 選好的 replica 交給最早在等的請求，長請求選到的 4090 可能被短請求拿走。
    # 不加 mixin 時，Ray 依 request id 精確配對（request_router.py 的 _fulfill_next_pending_request），
    # 內建看請求內容的 PrefixCacheAffinityRouter、KVAwareRouter 也都沒有用 FIFOMixin。
    # 也不加 LocalityMixin：就近優先會蓋過依類別選的卡型。
    def initialize_state(self, fractions: Dict[str, List[float]], in_grid: List[int], seed: Optional[int] = None):
        if any(len(v) != len(in_grid) for v in fractions.values()):
            raise ValueError("fractions 的每一列長度要等於 in_grid")
        self._x, self._grid = fractions, list(in_grid)
        self._rng = random.Random(seed)

    def _pair(self, replicas: List[RunningReplica]) -> List[RunningReplica]:
        return list(replicas) if len(replicas) <= 2 else self._rng.sample(list(replicas), 2)

    def _length(self, pr: Optional[PendingRequest]) -> Optional[int]:
        if pr is None:
            return None
        for a in [*pr.args, *pr.kwargs.values()]:
            n = in_len_of(a)
            if n is not None:
                return n
        return None

    def pick_type(self, types: List[str], in_len: int) -> Optional[str]:
        """依 x[卡型][格點] 抽卡型；只在 types（目前有 replica 的卡型）裡抽。"""
        k = nearest_index(in_len, self._grid)
        w = [self._x.get(g, [0.0] * len(self._grid))[k] for g in types]
        return self._rng.choices(types, w)[0] if sum(w) > 0 else None

    async def choose_replicas(self, candidate_replicas: List[RunningReplica],
                              pending_request: Optional[PendingRequest] = None) -> List[List[RunningReplica]]:
        if not candidate_replicas:
            return []
        fallback = self._pair(candidate_replicas)
        n = self._length(pending_request)
        if n is None:
            return [fallback]
        by_type = defaultdict(list)
        for r in candidate_replicas:
            by_type[r.replica_metadata.get("gpu")].append(r)
        g = self.pick_type([t for t in by_type if t is not None], n)
        return [fallback] if g is None else [self._pair(by_type[g]), fallback]
