"""假的 LLM deployment：在本機（不用 GPU）測路由器。

每個 replica 依自己的 rank 決定「卡型」，用 processor sharing 模擬處理速度：
請求的工作量 = in_len（沒有時用 tokens，給「路由器看不到長度」的測試）/ prefill_tps + out_len / decode_tps（秒，以這個卡型單獨處理一筆請求來算），
同時有 n 個請求時每個以 1/n 的速度前進（跟 analysis/routesim.py 的模型相同）。
"""
from __future__ import annotations

import asyncio
import time
from typing import Dict, List

from ray import serve


# max_ongoing_requests 跟 Ray Serve LLM 的預設相同（10**9，ray/llm/_internal/serve/constants.py），replica 不會拒絕請求；
# 用一般 Serve 的預設 5 時，滿了會拒絕，路由器會改用第二層的備援，就不是 SB 了。
@serve.deployment(max_ongoing_requests=10**9)
class MockLLM:
    def __init__(self, types: List[str], speed: Dict[str, Dict[str, float]]):
        rank = serve.get_replica_context().rank
        self.gpu = types[getattr(rank, "rank", rank) % len(types)]
        self.speed = speed[self.gpu]
        self.jobs: list = []  # [剩餘工作量（秒）, future]
        self.loop_task = None

    def record_replica_metadata(self) -> dict:
        return {"gpu": self.gpu}

    async def _ps(self):
        last = time.perf_counter()
        while self.jobs:
            await asyncio.sleep(0.002)
            now = time.perf_counter()
            share = (now - last) / len(self.jobs)
            last = now
            for job in list(self.jobs):
                job[0] -= share
                if job[0] <= 0:
                    self.jobs.remove(job)
                    job[1].set_result(None)
        self.loop_task = None

    async def __call__(self, req: dict) -> dict:
        work = req.get("in_len", req.get("tokens", 1)) / self.speed["prefill_tps"] + req.get("out_len", 1) / self.speed["decode_tps"]
        fut = asyncio.get_running_loop().create_future()
        self.jobs.append([work, fut])
        if self.loop_task is None:
            self.loop_task = asyncio.create_task(self._ps())
        await fut
        return {"gpu": self.gpu}
