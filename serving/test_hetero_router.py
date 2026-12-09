#!/usr/bin/env python3
"""HeteroRouter 在本機 Ray Serve 上的端對端檢查（不用 GPU，約 30 秒）。

3 個假 replica：2 個 "small"、1 個 "big"。兩個輸入格點：短（128）、長（3072）。
1. x = {短 → small, 長 → big}：每筆請求都要落在指定的卡型。
2. x = {短 → small 0.5 / big 0.5}：短請求約一半到 big（二項分佈 ±4σ）。
3. 拿不到輸入長度時退回一般的 P2C，不會出錯。
4. 第二階段（profiles，serving/policy.py）的閘門：small 的預算只放得下 1 筆短請求，同時送 30 筆短請求 →
   全部完成，而且每台 small 上同時最多 1 筆（多出來的在路由器裡等）。
5. 第二階段的溢流：small 池擁擠、big 池閒置 → 有短請求被送到 big；關掉溢流 → 一筆都沒有。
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

from serving.hetero_router import HeteroRouter, blocks_of, in_len_of, nearest_index  # noqa: E402
from serving.mock_llm import MockLLM  # noqa: E402
from analysis.routesim import Replica  # noqa: E402

TYPES = ["small", "small", "big"]
SPEED = {"small": {"prefill_tps": 20000, "decode_tps": 2000}, "big": {"prefill_tps": 60000, "decode_tps": 5000}}
GRID = [128, 3072]


def unit():
    assert in_len_of({"in_len": 7}) == 7 and in_len_of({"prompt": [1, 2, 3]}) == 3
    assert in_len_of({"prompt": "x" * 400}) == 100 and in_len_of({"messages": [{"content": "y" * 80}]}) == 20
    assert in_len_of("hello") is None and in_len_of({"foo": 1}) is None
    # 2.3 的前綴塊：token id 16 個一塊、文字 64 個字元一塊；前綴相同的兩筆前面的塊相同
    assert len(blocks_of({"prompt": list(range(40))})) == 2 and len(blocks_of({"prompt": "a" * 130})) == 2
    assert blocks_of({"messages": [{"content": "q" * 128 + "r"}]})[:2] == blocks_of({"prompt": "q" * 128 + "s" * 64})[:2]
    assert [nearest_index(v, [128, 512, 3072]) for v in (1, 300, 400, 5000)] == [0, 0, 1, 2]  # 線性最近（D6）
    r = HeteroRouter.__new__(HeteroRouter)
    r.initialize_state({"small": [1.0, 0.0], "big": [0.0, 1.0]}, GRID, seed=0)
    assert r.pick_type(["small", "big"], 100) == "small" and r.pick_type(["small", "big"], 4000) == "big"
    assert r.pick_type(["small"], 4000) is None  # 那個格點的卡型目前沒有 replica → 退回 P2C
    asyncio.run(mock_ps())
    asyncio.run(adapter_bookkeeping())


async def adapter_bookkeeping():
    """第二階段的記帳（不用 Ray）：選定後被取消的請求要被清掉；被拒絕的舊嘗試晚到的完成回呼不能扣掉重試的記帳。"""
    from types import SimpleNamespace as NS
    rep = lambda k, g: NS(replica_id=NS(unique_id=k), replica_metadata={"gpu": g}, routing_stats={})  # noqa: E731
    cands = [rep("s1", "small"), rep("b1", "big")]
    r = HeteroRouter.__new__(HeteroRouter)
    r.initialize_state({"small": [1.0, 0.0], "big": [0.0, 1.0]}, GRID, seed=0, out_est={128: 64, 3072: 64},
                       spill=False, profiles={"small": [20000, 1000], "big": [60000, 100000]})
    loop = asyncio.get_running_loop()
    pr = lambda rid: NS(args=[{"in_len": 128}], kwargs={}, metadata=NS(internal_request_id=rid),  # noqa: E731
                        future=loop.create_future())
    a = pr("a")
    assert (await r.choose_replicas(cands, a))[0][0].replica_id.unique_id == "s1" and "a" in r._policy.inflight
    a.future.cancel()  # 選定後、送出前被取消：不會有完成回呼
    await r.choose_replicas(cands, pr("b"))
    assert "a" not in r._policy.inflight and "b" in r._policy.inflight
    c = pr("c")
    await r.choose_replicas(cands, c)  # 第一次嘗試記在 s1
    r._policy.inflight["c"] = ("b1",) + r._policy.inflight["c"][1:]  # 假裝重試後記在別台
    r.on_request_completed(NS(unique_id="s1"), "c")  # 舊嘗試晚到的完成回呼
    assert "c" in r._policy.inflight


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


def deploy(fractions, name, **policy_kw):
    cfg = RequestRouterConfig(request_router_class=HeteroRouter,
                              request_router_kwargs={"fractions": fractions, "in_grid": GRID, "seed": 1, **policy_kw})
    app = MockLLM.options(num_replicas=len(TYPES), request_router_config=cfg,
                          ray_actor_options={"num_cpus": 0}).bind(TYPES, SPEED)  # 好幾個 app 同時存在也排得進去
    return serve.run(app, name=name, route_prefix=f"/{name}")


async def send(handle, reqs, raw=False):
    out = await asyncio.gather(*(handle.remote(q) for q in reqs))
    return out if raw else Counter((q.get("in_len"), o["gpu"]) for q, o in zip(reqs, out))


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

        out_est = {128: 64, 3072: 64}
        h = deploy({"small": [1.0, 0.0], "big": [0.0, 1.0]}, "gate", out_est=out_est, spill=False,
                   profiles={"small": [20000, 200], "big": [60000, 100000]})
        out = asyncio.run(send(h, [short] * 30, raw=True))
        assert len(out) == 30 and all(o["gpu"] == "small" for o in out), out
        assert max(o["inflight"] for o in out) == 1, Counter(o["inflight"] for o in out)

        slow = {"in_len": 128, "out_len": 400}  # 每筆約 0.2 秒，讓 small 池擠起來
        h = deploy({"small": [1.0, 0.0], "big": [0.0, 1.0]}, "spill", out_est={128: 400, 3072: 64}, gate=False,
                   profiles={"small": [20000, 1000], "big": [60000, 100000]}, hi=0.8, lo=0.4)
        c_spill = asyncio.run(send(h, [slow] * 40))
        h = deploy({"small": [1.0, 0.0], "big": [0.0, 1.0]}, "nospill", out_est={128: 400, 3072: 64}, gate=False,
                   spill=False, profiles={"small": [20000, 1000], "big": [60000, 100000]})
        c_none = asyncio.run(send(h, [slow] * 40))
        assert c_spill[(128, "big")] > 0 and c_none[(128, "big")] == 0, (c_spill, c_none)
        print("OK", dict(c), "spill:", dict(c_spill))
    finally:
        serve.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
