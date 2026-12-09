"""異質卡路由器：先依 LP 的比例 x[卡型][輸入長度格點] 選卡型，再在同型的 replica 間選一台。

兩種模式：
- 只給 fractions、in_grid（舊的 SB 路由器，docs/router.md）：選好卡型後回傳兩台，由 Ray 依佇列長度二選一（P2C）。
- 再給 profiles（第二階段，HackMD 12/06 2.1–2.4）：決定交給 serving/policy.py 的 HeteroPolicy——跨卡型黏滯（2.3 B）、
  跨池溢流、token 級且前綴感知的 P2C（2.2、2.3 A）、token 預算閘門。前綴塊由 prompt 文字算（4 × 16 個字元一塊，
  同 Ray 內建 PrefixCacheAffinityRouter 用文字比對）。閘門關著時先等「有請求完成」（最多 50 ms）再回傳 []，Ray 會再呼叫一次
  （request_router.py 的 _choose_replicas_with_backoff），等於在路由器排隊。不能直接回傳 []：沒有設
  routing_context.should_backoff 時 Ray 會立刻重試、整個迴圈不讓出事件迴圈，完成的回呼永遠跑不到（2026-12-07 本機測試卡死）。
  記帳：選定時就記成 in-flight（閘門要立刻看到），Ray 重試同一筆時先撤回上一次的選擇；on_request_completed 扣掉。
  Ray 2.60 預設開 strict max_ongoing（default_impl.py 約第 213 行；Ray Client 裡才關）：replica 先回覆收不收，
  收了才呼叫 on_request_routed，拒絕的那次被取消、也會呼叫一次 on_request_completed（router.py 約第 1057–1086 行）。
  所以 strict 時（看到過 on_request_routed）只認「接受的那台」的完成回呼，前綴也在 on_request_routed 才記（HackMD 2.3）；
  ponytail: 拒絕的那次的完成回呼若晚於重試被同一台接受才到，會被當成真的完成（提早扣帳）；它在取消時就排進事件迴圈、
  重試要等 replica 的回覆，實際上不會晚到，要嚴格區分得 Ray 回呼帶上嘗試的序號。
  replica 有 record_routing_stats（回傳 tokens、prefill、seqs、t）時，併入它的快照（多個路由器時用，policy.observe）；
  回傳裡有 kv_usage、preemptions、waiting（、kv_tokens）時當成 /metrics 的輪詢結果（policy.observe_metrics；
  Ray 依 request_routing_stats_period_s 定期向 replica 要，等於 HackMD 2.4 的背景輪詢）。
  注意：Ray Serve LLM 的 LLMServer.record_routing_stats 回傳的是 KV events 的端點（給 KVAwareRouter），不含這些值，
  要用的話 replica 得自己回報；沒有時 policy 用路由器自己的 in-flight 估 KV 使用率，preemption 回饋不會作用。

Ray Serve 2.60 的自訂路由器（alpha API）。用法：

    from ray.serve.config import RequestRouterConfig
    LLMDeployment.options(request_router_config=RequestRouterConfig(
        request_router_class="serving.hetero_router.HeteroRouter",
        request_router_kwargs={"fractions": {"rtx5060": [...], "rtx4090": [...]},
                               "in_grid": [128, 512, 1024, 2048, 3072]}))

- 每個 replica 要實作 `record_replica_metadata()`，回傳 {"gpu": 卡型名稱}（卡型名稱要跟 fractions 的 key 一樣）；
  或給 type_resource={"rtx5060": "GPU_5060", ...}：由 ray.nodes() 查每個節點的自訂 resource，依 replica 的 node_id
  對到卡型（HackMD 2.1 的作法；兩者都有時 metadata 優先）。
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
    from serving.policy import BLOCK, HeteroPolicy, TypeProfile, block_hashes
except ImportError:  # 直接把 serving/ 放進 sys.path 時
    from policy import BLOCK, HeteroPolicy, TypeProfile, block_hashes

CHARS_PER_TOKEN = 4  # ponytail: 文字長度 / 4 估 token 數；要準的話改用模型的 tokenizer


def prompt_of(arg: Any):
    """請求參數裡的 prompt：token id 的 list、文字，或 None（認不得）。"""
    if isinstance(arg, dict):
        prompt, messages = arg.get("prompt"), arg.get("messages")
    else:
        prompt, messages = getattr(arg, "prompt", None), getattr(arg, "messages", None)
    if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
        return prompt
    if isinstance(prompt, str):
        return prompt
    if isinstance(messages, list):
        return "".join(str(m.get("content", "") if isinstance(m, dict) else getattr(m, "content", ""))
                       for m in messages)
    return None


def in_len_of(arg: Any) -> Optional[int]:
    """從一個請求參數估計輸入 token 數；認不得就回傳 None。"""
    if isinstance(arg, dict) and isinstance(arg.get("in_len"), int):
        return arg["in_len"]
    p = prompt_of(arg)
    if p is None:
        return None
    return len(p) if isinstance(p, list) else max(1, len(p) // CHARS_PER_TOKEN)


def blocks_of(arg: Any) -> Optional[List[int]]:
    """2.3 的前綴塊：token id 每 16 個一塊；文字每 4 × 16 個字元一塊（跟 in_len 的估法一致）。"""
    p = prompt_of(arg)
    if p is None:
        return None
    return block_hashes(p, BLOCK if isinstance(p, list) else BLOCK * CHARS_PER_TOKEN)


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
                         spill: bool = True, gate: bool = True, bucket_upper: Optional[List[int]] = None,
                         sticky: bool = True, type_resource: Optional[Dict[str, str]] = None):
        if any(len(v) != len(in_grid) for v in fractions.values()):
            raise ValueError("fractions 的每一列長度要等於 in_grid")
        self._x, self._grid = fractions, list(in_grid)
        self._rng = random.Random(seed)
        self._policy = None
        self._freed = asyncio.Event()
        self._primary: Dict[str, str] = {}
        self._seen: Dict[str, float] = {}  # replica → 已併入的 routing_stats 時間
        self._node_type: Dict[str, str] = {}  # node_id → 卡型（type_resource，HackMD 2.1）
        self._type_resource, self._nodes_t = type_resource or {}, -1e9
        self._refresh_nodes()
        self._strict = False  # 看到過 on_request_routed（Ray 的 strict max_ongoing）
        self._accepted: Dict[str, str] = {}  # request id → 接受它的 replica（strict 時）
        self._blk: Dict[str, Any] = {}  # request id → (選的 replica, 前綴塊)，等 on_request_routed 再記
        if profiles is not None:
            x = {g: {str(b): float(v) for b, v in zip(in_grid, row)} for g, row in fractions.items()}
            self._policy = HeteroPolicy(x, in_grid, {g: TypeProfile(*v) for g, v in profiles.items()},
                                        {int(k): float(v) for k, v in (out_est or {}).items()}, hi=hi, lo=lo,
                                        deadline=deadline, spill=spill, gate=gate, rng=random.Random(seed),
                                        upper=bucket_upper, sticky=sticky)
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

    def _blocks(self, pr: PendingRequest) -> Optional[List[int]]:
        for a in [*pr.args, *pr.kwargs.values()]:
            b = blocks_of(a)
            if b is not None:
                return b
        return None

    def _refresh_nodes(self):
        """由 ray.nodes() 的自訂 resource 建 node_id → 卡型；新節點加入時重查（最多每 10 秒一次）。"""
        if not self._type_resource or time.time() - self._nodes_t < 10:
            return
        import ray
        self._nodes_t = time.time()
        for nd in ray.nodes():
            for g, res in self._type_resource.items():
                if nd.get("Alive") and nd.get("Resources", {}).get(res):
                    self._node_type[nd["NodeID"]] = g

    def _gpu(self, r: RunningReplica) -> Optional[str]:
        g = r.replica_metadata.get("gpu") or self._node_type.get(r.node_id)
        if g is None and self._type_resource:
            self._refresh_nodes()
            g = self._node_type.get(r.node_id)
        return g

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
            by_type[self._gpu(r)].append(r)
        g = self.pick_type([t for t in by_type if t is not None], n)
        return [fallback] if g is None else [self._pair(by_type[g]), fallback]

    # ---------- 第二階段（policy） ----------
    async def _choose_policy(self, cands: List[RunningReplica], pr: PendingRequest, n: int) -> List[List[RunningReplica]]:
        by_id = {r.replica_id.unique_id: r for r in cands if self._gpu(r) is not None}  # 不知道卡型的不參與
        if not by_id:
            return [self._pair(cands)]
        pol = self._policy
        if set(by_id) != set(pol.rep):
            pol.set_replicas({k: self._gpu(r) for k, r in by_id.items()})
        for k, r in by_id.items():  # replica 回報的快照（有的話）
            s = getattr(r, "routing_stats", None) or {}
            if "t" in s and s["t"] != self._seen.get(k):
                self._seen[k] = s["t"]
                if "tokens" in s:
                    pol.observe(k, s["tokens"], s["prefill"], s["seqs"], s["t"])
                if "kv_usage" in s:
                    pol.observe_metrics(k, s["kv_usage"], s.get("preemptions", 0.0), s.get("waiting", 0.0),
                                        s.get("kv_tokens"))
        now = time.time()
        for old_id, old_pr in list(self._pending.items()):  # 選定後被取消的請求不會有完成回呼：在這裡清掉
            if old_pr.future.cancelled() and old_id in pol.inflight:
                pol.on_done(old_id, t=now)
                del self._pending[old_id]
                self._accepted.pop(old_id, None)
                self._blk.pop(old_id, None)
        rid = pr.metadata.internal_request_id
        if rid in pol.inflight:  # 重試（上一次選的 replica 拒絕了、或閘門重試）：上一次的不算
            pol.on_done(rid, t=now)
        if len(self._primary) > 10000:  # ponytail: 在閘門等到被取消的請求不會清掉；太多時整個清空（只影響重抽主卡型）
            self._primary.clear()
        g = self._primary.setdefault(rid, pol.primary(n))  # 每筆只抽一次主卡型
        blocks = self._blocks(pr)
        k = pol.choose(n, g, blocks)
        if k is None:  # 閘門：等有請求完成（或 50 ms）再讓 Ray 重試
            self._freed.clear()
            try:
                await asyncio.wait_for(self._freed.wait(), timeout=0.05)
            except asyncio.TimeoutError:
                pass
            return []
        pol.on_routed(rid, k, n, t=now, blocks=None if self._strict else blocks)
        self._blk[rid] = (k, blocks)
        self._pending[rid] = pr
        self._primary.pop(rid, None)
        return [[by_id[k]]]

    def on_request_routed(self, pending_request: PendingRequest, replica_id, result) -> None:
        """replica 接受了（strict max_ongoing）：記下是哪一台，這時才記前綴（HackMD 2.3 的 on_request_routed）。"""
        if self._policy is None:
            return
        self._strict = True
        rid, uid = pending_request.metadata.internal_request_id, replica_id.unique_id
        self._accepted[rid] = uid
        k, blocks = self._blk.pop(rid, (None, None))
        if blocks and k == uid:
            self._policy.remember(uid, blocks)

    def on_request_completed(self, replica_id, internal_request_id: str) -> None:
        pol = self._policy
        if pol is None:
            return
        uid = replica_id.unique_id
        if self._strict and self._accepted.get(internal_request_id) != uid:
            return  # 被拒絕的那次嘗試（Ray 取消它時也會呼叫）：記帳在重試時已經撤回
        # 只扣「現在記在這台」的那一次：被拒絕的舊嘗試晚到的完成回呼不能扣掉重試的記帳
        if pol.inflight.get(internal_request_id, (None,))[0] == uid:
            pol.on_done(internal_request_id, t=time.time())
            self._pending.pop(internal_request_id, None)
            self._freed.set()
        self._accepted.pop(internal_request_id, None)
        self._blk.pop(internal_request_id, None)
