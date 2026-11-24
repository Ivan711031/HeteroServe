#!/usr/bin/env python3
"""HeteroRouter 在本機 Ray Serve 上的端對端檢查（不用 GPU，約 30 秒）。

3 個假 replica：2 個 "small"、1 個 "big"。兩個輸入格點：短（128）、長（3072）。
1. x = {短 → small, 長 → big}：每筆請求都要落在指定的卡型。
2. x = {短 → small 0.5 / big 0.5}：短請求約一半到 big（二項分佈 ±4σ）。
3. 拿不到輸入長度時退回一般的 P2C，不會出錯。
另外不用 Ray 檢查 MockLLM 的 processor sharing。

用法：.venv/bin/python serving/test_hetero_router.py
"""
import asyncio
import itertools
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ray  # noqa: E402
from ray import serve  # noqa: E402
from ray.serve.config import RequestRouterConfig  # noqa: E402

from serving.hetero_router import HeteroRouter, in_len_of, nearest_index  # noqa: E402
from serving.mock_llm import MockLLM  # noqa: E402
from analysis.routesim import Replica  # noqa: E402

TYPES = ["small", "small", "big"]
SPEED = {"small": {"prefill_tps": 20000, "decode_tps": 2000}, "big": {"prefill_tps": 60000, "decode_tps": 5000}}
GRID = [128, 3072]


def unit():
    assert in_len_of({"in_len": 7}) == 7 and in_len_of({"prompt": [1, 2, 3]}) == 3
    assert in_len_of({"prompt": "x" * 400}) == 100 and in_len_of({"messages": [{"content": "y" * 80}]}) == 20
    assert in_len_of("hello") is None and in_len_of({"foo": 1}) is None
    assert [nearest_index(v, [128, 512, 3072]) for v in (1, 300, 400, 5000)] == [0, 0, 1, 2]  # 線性最近（D6）
    r = HeteroRouter.__new__(HeteroRouter)
    r.initialize_state({"small": [1.0, 0.0], "big": [0.0, 1.0]}, GRID, seed=0)
    assert r.pick_type(["small", "big"], 100) == "small" and r.pick_type(["small", "big"], 4000) == "big"
    assert r.pick_type(["small"], 4000) is None  # 那個格點的卡型目前沒有 replica → 退回 P2C
    asyncio.run(mock_ps())


async def mock_ps():
    """MockLLM 的 processor sharing：工作量 0.1、0.2 秒同時到 → 0.2、0.3 秒完成（不用 Ray）。"""
    m = MockLLM.func_or_class.__new__(MockLLM.func_or_class)
    m.gpu, m.me, m.speed, m.rep, m.futs, m.ids, m.timer = "x", "m", {"nu": [10.0, 5.0]}, Replica(0), {}, itertools.count(), None
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    async def timed(c):
        await m({"cls": c})
        return loop.time() - t0
    got = await asyncio.gather(timed(0), timed(1))
    assert abs(got[0] - 0.2) < 0.01 and abs(got[1] - 0.3) < 0.01, got


def deploy(fractions, name):
    cfg = RequestRouterConfig(request_router_class=HeteroRouter,
                              request_router_kwargs={"fractions": fractions, "in_grid": GRID, "seed": 1})
    app = MockLLM.options(num_replicas=len(TYPES), request_router_config=cfg).bind(TYPES, SPEED)
    return serve.run(app, name=name, route_prefix=f"/{name}")


async def send(handle, reqs):
    out = await asyncio.gather(*(handle.remote(q) for q in reqs))
    return Counter((q.get("in_len"), o["gpu"]) for q, o in zip(reqs, out))


def main():
    unit()
    ray.init(num_cpus=8, include_dashboard=False, runtime_env={"env_vars": {"PYTHONPATH": str(ROOT)}},
             logging_level="ERROR")
    try:
        short, long_ = {"in_len": 128, "out_len": 32}, {"in_len": 3072, "out_len": 32}
        h = deploy({"small": [1.0, 0.0], "big": [0.0, 1.0]}, "split")
        c = asyncio.run(send(h, [short] * 40 + [long_] * 40))
        assert c == Counter({(128, "small"): 40, (3072, "big"): 40}), c

        h = deploy({"small": [0.5, 0.0], "big": [0.5, 1.0]}, "half")
        c = asyncio.run(send(h, [short] * 200))
        assert 100 - 4 * 7.1 <= c[(128, "big")] <= 100 + 4 * 7.1, c  # 二項 n=200, p=0.5：σ ≈ 7.1

        c = asyncio.run(send(h, [{"tokens": 128, "out_len": 1} for _ in range(10)]))
        assert sum(c.values()) == 10, c  # 沒有輸入長度：退回 P2C
        print("OK", dict(c))
    finally:
        serve.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
