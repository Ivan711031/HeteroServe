"""假的 LLM deployment：在本機（不用 GPU）測路由器。

每個 replica 依自己的 rank 決定「卡型」，用 processor sharing 模擬處理速度，跟 analysis/routesim.py 用同一個 Replica 類別
（同時有 n 個請求時每個以 1/n 的速度前進，完成時間用計時器準確排定，不是定期檢查）。
請求的工作量（秒，以這個卡型單獨處理一筆請求來算）：
- 請求有 "cls" 時 = 1 / speed[卡型]["nu"][cls]（routesim 的 toy 例子用）；
- 否則 = in_len（沒有時用 tokens，給「路由器看不到長度」的測試）/ prefill_tps + out_len / decode_tps。
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
from typing import Dict, List

from ray import serve

from analysis.routesim import Replica


# max_ongoing_requests 跟 Ray Serve LLM 的預設相同（10**9，ray/llm/_internal/serve/constants.py），replica 不會拒絕請求；
# 用一般 Serve 的預設 5 時，滿了會拒絕，路由器會改用第二層的備援，就不是 SB 了。
@serve.deployment(max_ongoing_requests=10**9)
class MockLLM:
    def __init__(self, types: List[str], speed: Dict[str, dict]):
        rank = serve.get_replica_context().rank
        self.gpu = types[getattr(rank, "rank", rank) % len(types)]
        self.speed = speed[self.gpu]
        self.rep = Replica(0)
        self.futs: dict = {}
        self.ids = itertools.count()
        self.timer = None
        self.me = serve.get_replica_context().replica_id.unique_id

    def record_replica_metadata(self) -> dict:
        return {"gpu": self.gpu, "replica": self.me}

    def _work(self, req: dict) -> float:
        if "cls" in req:
            return 1.0 / self.speed["nu"][req["cls"]]
        return (req.get("in_len", req.get("tokens", 1)) / self.speed["prefill_tps"]
                + req.get("out_len", 1) / self.speed["decode_tps"])

    def _schedule(self, loop):
        if self.timer:
            self.timer.cancel()
        nd = self.rep.next_done()
        self.timer = loop.call_at(nd, self._done, loop) if self.rep.jobs else None

    def _done(self, loop):
        self.rep.advance(loop.time())
        while self.rep.jobs and self.rep.jobs[0][0] <= self.rep.V + 1e-9:  # call_at 可能早一個時鐘解析度觸發
            fin, k = heapq.heappop(self.rep.jobs)
            self.rep.sum_finish = self.rep.sum_finish - fin if self.rep.jobs else 0.0
            f = self.futs.pop(k)
            if not f.done():  # 客戶端取消時 future 已結束；工作量照算
                f.set_result(None)
        self._schedule(loop)

    async def __call__(self, req: dict) -> dict:
        loop = asyncio.get_running_loop()
        self.rep.advance(loop.time())
        k, w = next(self.ids), self._work(req)
        at = len(self.rep.jobs) + 1  # 這筆進來時，這個 replica 上同時在跑的請求數（含自己）
        self.futs[k] = fut = loop.create_future()
        heapq.heappush(self.rep.jobs, (self.rep.V + w, k))
        self.rep.sum_finish += self.rep.V + w
        self._schedule(loop)
        await fut
        return {"gpu": self.gpu, "replica": self.me, "inflight": at}
