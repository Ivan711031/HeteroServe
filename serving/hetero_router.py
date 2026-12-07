"""異質卡路由器：先依 LP 的比例 x[卡型][輸入長度格點] 選卡型，再在同型的 replica 間選一台。

兩種模式：
- 只給 fractions、in_grid（舊的 SB 路由器，docs/router.md）：選好卡型後回傳兩台，由 Ray 依佇列長度二選一（P2C）。
- 再給 profiles（第二階段，HackMD 12/06 2.1/2.2/2.4）：決定交給 serving/policy.py 的 HeteroPolicy——跨池溢流、
  token 級 P2C、token 預算閘門。閘門關著時先等「有請求完成」（最多 50 ms）再回傳 []，Ray 會再呼叫一次
  （request_router.py 的 _choose_replicas_with_backoff），等於在路由器排隊。不能直接回傳 []：沒有設
  routing_context.should_backoff 時 Ray 會立刻重試、整個迴圈不讓出事件迴圈，完成的回呼永遠跑不到（2026-12-07 本機測試卡死）。選定時就記成 in-flight（Ray 2.60 預設的送出路徑不會呼叫
  on_request_routed，只有開了 strict max_ongoing 才會；router.py 約第 1060 行），Ray 重試同一筆時先撤回上一次的選擇；
  on_request_completed 扣掉；
  replica 有 record_routing_stats（回傳 tokens、prefill、seqs、t）時，併入它的快照（多個路由器時用，policy.observe）。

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

import asyncio
import random
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

from ray.serve.request_router import PendingRequest, RequestRouter, RunningReplica

try:
    from serving.policy import HeteroPolicy, TypeProfile
except ImportError:  # 直接把 serving/ 放進 sys.path 時
    from policy import HeteroPolicy, TypeProfile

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
    def initialize_state(self, fractions: Dict[str, List[float]], in_grid: List[int], seed: Optional[int] = None,
                         profiles: Optional[Dict[str, List[float]]] = None, out_est: Optional[Dict[int, float]] = None,
                         hi: float = 0.8, lo: float = 0.4, deadline: Optional[float] = None,
                         spill: bool = True, gate: bool = True, bucket_upper: Optional[List[int]] = None):
        if any(len(v) != len(in_grid) for v in fractions.values()):
            raise ValueError("fractions 的每一列長度要等於 in_grid")
        self._x, self._grid = fractions, list(in_grid)
        self._rng = random.Random(seed)
        self._policy = None
        self._freed = asyncio.Event()
        self._primary: Dict[str, str] = {}
        if profiles is not None:
            x = {g: {str(b): float(v) for b, v in zip(in_grid, row)} for g, row in fractions.items()}
            self._policy = HeteroPolicy(x, in_grid, {g: TypeProfile(*v) for g, v in profiles.items()},
                                        {int(k): float(v) for k, v in (out_est or {}).items()}, hi=hi, lo=lo,
                                        deadline=deadline, spill=spill, gate=gate, rng=random.Random(seed),
                                        upper=bucket_upper)
            if not out_est:  # 沒給的話預算只算輸入，閘門會放進比預期多的請求
                import logging
                logging.getLogger("ray.serve").warning("HeteroRouter: 沒有 out_est，token 預算不含輸出")
            self._pending: Dict[str, PendingRequest] = {}  # 選定但還沒完成的請求（偵測取消用）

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
        if self._policy is not None:
            return await self._choose_policy(candidate_replicas, pending_request, n)
        by_type = defaultdict(list)
        for r in candidate_replicas:
            by_type[r.replica_metadata.get("gpu")].append(r)
        g = self.pick_type([t for t in by_type if t is not None], n)
        return [fallback] if g is None else [self._pair(by_type[g]), fallback]

    # ---------- 第二階段（policy） ----------
    async def _choose_policy(self, cands: List[RunningReplica], pr: PendingRequest, n: int) -> List[List[RunningReplica]]:
        by_id = {r.replica_id.unique_id: r for r in cands}
        pol = self._policy
        if set(by_id) != set(pol.rep):
            pol.set_replicas({k: r.replica_metadata.get("gpu") for k, r in by_id.items()})
        for k, r in by_id.items():  # replica 回報的快照（有的話）
            s = getattr(r, "routing_stats", None) or {}
            if "t" in s and s["t"] != pol.load[k].snap_t:
                pol.observe(k, s["tokens"], s["prefill"], s["seqs"], s["t"])
        now = time.time()
        for old_id, old_pr in list(self._pending.items()):  # 選定後被取消的請求不會有完成回呼：在這裡清掉
            if old_pr.future.cancelled() and old_id in pol.inflight:
                pol.on_done(old_id, t=now)
                del self._pending[old_id]
        rid = pr.metadata.internal_request_id
        if rid in pol.inflight:  # 重試（上一次選的 replica 拒絕了、或閘門重試）：上一次的不算
            pol.on_done(rid, t=now)
        if len(self._primary) > 10000:  # ponytail: 在閘門等到被取消的請求不會清掉；太多時整個清空（只影響重抽主卡型）
            self._primary.clear()
        g = self._primary.setdefault(rid, pol.primary(n))  # 每筆只抽一次主卡型
        k = pol.choose(n, g)
        if k is None:  # 閘門：等有請求完成（或 50 ms）再讓 Ray 重試
            self._freed.clear()
            try:
                await asyncio.wait_for(self._freed.wait(), timeout=0.05)
            except asyncio.TimeoutError:
                pass
            return []
        pol.on_routed(rid, k, n, t=now)
        self._pending[rid] = pr
        self._primary.pop(rid, None)
        return [[by_id[k]]]

    def on_request_completed(self, replica_id, internal_request_id: str) -> None:
        pol = self._policy
        # 只扣「現在記在這台」的那一次：被拒絕的舊嘗試晚到的完成回呼不能扣掉重試的記帳
        if pol is not None and pol.inflight.get(internal_request_id, (None,))[0] == replica_id.unique_id:
            pol.on_done(internal_request_id, t=time.time())
            self._pending.pop(internal_request_id, None)
            self._freed.set()
