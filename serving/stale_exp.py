#!/usr/bin/env python3
"""docs/router.md 第 9 節：模擬器（analysis/routesim.py）對 Ray Serve 2.60 路由器快取的模型，跟真實的 Ray Serve 比（Phase 3）。

拓樸跟 Ray Serve LLM 的預設 app 相同：driver → Ingress（R 個 replica，各有一個路由器）→ MockLLM（15 個 replica，Ray 預設 P2C）。
MockLLM 用 routesim 的 processor sharing，所以兩邊只差在「路由器」：一邊是 routesim 的模型，一邊是 Ray 本身。

toy 例子同 test_routesim.py：5060 型 ν = (4, 1)、4090 型 ν = (8, 6)，12 + 3 個 replica，兩類各半，λ = 0.8 × Λ_P2C 上界。
時間縮放 SCALE：真實執行時 ν、λ 乘 SCALE，快取期限、時間長度除以 SCALE；結果換回模型時間（秒）再比。
在模型裡這是準確的換算（所有事件時間同除 SCALE），只有 Ray 本身的延遲（約毫秒）不會縮放。

用法（依序；predict 不看任何真實資料）：
  .venv/bin/python serving/stale_exp.py predict --out results/routing_mock/pred.json
  .venv/bin/python serving/stale_exp.py run --R 8 --ttl 10 --out results/routing_mock/R8_T10.json   # 每個設定約 6 分鐘
  .venv/bin/python serving/stale_exp.py check results/routing_mock/pred.json results/routing_mock/R*_T*.json
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import gc
import gzip
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import routesim as S  # noqa: E402
from upper_bound import p2c_bound  # noqa: E402

NU, N, P = [[4.0, 1.0], [8.0, 6.0]], [12, 3], [0.5, 0.5]
LAM = 0.8 * p2c_bound(NU, N, P)
DURATION, WARMUP = 1200.0, 200.0  # 模型時間（秒），同 test_routesim.py
CONFIGS = [(1, 10.0), (8, 0.0), (8, 10.0)]  # (R, 快取期限 T)
SEEDS = range(5)
SCALE = 4.0
BAND = 0.15
LAG_P99_MAX = 0.1  # 模型時間；同 estimate.py D12
TYPES = ["small"] * N[0] + ["big"] * N[1]


def key(R, ttl):
    return f"R{R}_T{ttl:g}"


def predict(out):
    sims = {key(R, ttl): [S.p99(S.simulate(NU, N, P, LAM, DURATION, "p2c", R=R, ttl=ttl, seed=100 + sd),
                                WARMUP, DURATION) for sd in SEEDS] for R, ttl in CONFIGS}
    ratio = [a / b for a, b in zip(sims["R8_T10"], sims["R8_T0"])]  # 同一個 seed = 同一串到達，成對
    pred = dict(lam=LAM, scale=SCALE, seeds=list(SEEDS), p99=sims, ratio_T10_T0=ratio,
                intervals={k: [(1 - BAND) * min(v), (1 + BAND) * max(v)] for k, v in [*sims.items(), ("ratio", ratio)]})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(pred, indent=2))
    print(json.dumps(pred["intervals"], indent=2))


def run(R, ttl, out, seed):
    # 快取期限要在 ray.init 之前設在環境裡，raylet 與所有 worker 才會繼承。
    # 放在 deployment 的 runtime_env 裡沒用：replica 裡的路由器用的是另一份模組副本，期限仍是 10 秒（2026-11-24 實測，見 docs/router.md 第 9 節）。
    os.environ["RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S"] = str(ttl / SCALE)
    import ray
    from ray import serve

    from serving.mock_llm import MockLLM

    quiet = {"enable_access_log": False}

    @serve.deployment(max_ongoing_requests=10**9, ray_actor_options={"num_cpus": 0}, logging_config=quiet)
    class Ingress:  # 跟 OpenAiIngress 一樣：每個 replica 用自己的 handle（= 自己的路由器）把請求交給 LLM deployment
        def __init__(self, llm):
            self.llm, self.me = llm, serve.get_replica_context().replica_id.unique_id

        async def __call__(self, req):
            return {**await self.llm.remote(req), "router": self.me}

        def cache_ttl(self):  # 這個 replica 裡路由器快取實際的期限（秒，真實時間）
            return self.me, sorted({o._staleness_timeout_s for o in gc.get_objects()
                                    if type(o).__name__ == "ReplicaQueueLengthCache"})

    speed = {"small": {"nu": [v * SCALE for v in NU[0]]}, "big": {"nu": [v * SCALE for v in NU[1]]}}
    ray.init(num_cpus=8, include_dashboard=False, logging_level="ERROR", runtime_env={"env_vars": {"PYTHONPATH": str(ROOT)}})
    try:
        llm = MockLLM.options(num_replicas=len(TYPES), ray_actor_options={"num_cpus": 0}, logging_config=quiet).bind(TYPES, speed)
        h = serve.run(Ingress.options(num_replicas=R).bind(llm), name="stale", route_prefix=None)
        rows, ttls = asyncio.run(drive(h, seed))
    finally:
        serve.shutdown()
        ray.shutdown()
    write(rows, R, ttl, out, ttls)


async def drive(h, seed):
    """open-loop Poisson（真實時間）：到達時刻與類別事先由 seed 決定；延遲從排定的到達時刻算起。"""
    rng = random.Random(seed)
    lam, dur = LAM * SCALE, DURATION / SCALE
    sched, t = [], rng.expovariate(lam)
    while t < dur:
        sched.append((t, rng.choices(range(len(P)), P)[0]))
        t += rng.expovariate(lam)
    for _ in range(20 * N[0]):  # 暖身：讓每個 Ingress replica 的 handle 先建好路由器（不計入結果）
        await h.remote({"cls": 0})
    ttls = dict([await h.cache_ttl.remote() for _ in range(20 * N[0])])
    loop = asyncio.get_running_loop()
    rows, tasks = [], []

    async def one(k, at, c):
        sent = loop.time()
        r = dict(k=k, cls=c, start_ts=(at - t0) * SCALE, lag_s=(sent - at) * SCALE, ok=0, e2e_s=None, error="")
        try:
            o = await h.remote({"cls": c})
            r.update(ok=1, e2e_s=(loop.time() - at) * SCALE, gpu=o["gpu"], replica=o["replica"], router=o["router"])
        except Exception as e:  # noqa: BLE001 — 失敗的請求要記下來（validity）
            r["error"] = repr(e)[:200]
        rows.append(r)

    t0 = loop.time() + 0.5
    for k, (at, c) in enumerate(sched):
        delay = t0 + at - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(k, t0 + at, c)))
    await asyncio.wait(tasks, timeout=120)
    return rows, ttls


def write(rows, R, ttl, out, ttls):
    import ray
    end = DURATION
    lag = np.percentile([r["lag_s"] for r in rows], 99)
    fails = [r for r in rows if not r["ok"]]
    for r in rows:  # 跟模擬器同一個估計法：到 end 還沒完成的以 end − 到達時間計
        if r["ok"] and r["start_ts"] + r["e2e_s"] > end:
            r["ok"], r["e2e_s"] = 0, None
    ok = [r for r in rows if r["ok"]]
    summary = dict(R=R, ttl=ttl, scale=SCALE, lam=LAM, n=len(rows), failed=len(fails),
                   lag_p99_s=float(lag), cache_ttl_seen=ttls, p99=S.p99(rows, WARMUP, end),
                   gpu_of_replica=dict(Counter(g for _, g in {(r["replica"], r["gpu"]) for r in ok})),
                   per_router=sorted(Counter(r["router"] for r in ok).values()),
                   per_gpu=dict(Counter(r["gpu"] for r in ok)),
                   ray=ray.__version__, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    # 有效：送出延遲的 p99 ≤ 0.1 秒（模型時間）、沒有失敗、卡型正好 12 + 3、R 個路由器都有用到、
    # 每個 Ingress 的路由器快取期限都等於設定值（2026-11-24 第一次執行後加上，見 docs/router.md 第 9 節）
    summary["valid"] = bool(lag <= LAG_P99_MAX and not fails and summary["gpu_of_replica"] == {"small": N[0], "big": N[1]}
                            and len(summary["per_router"]) == R and len(ttls) == R
                            and all(v == [ttl / SCALE] for v in ttls.values()))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    with gzip.open(out.with_suffix(".csv.gz"), "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "cls", "start_ts", "lag_s", "ok", "e2e_s", "error", "gpu", "replica", "router"])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2))


def check(pred_path, run_paths):
    pred = json.loads(Path(pred_path).read_text())
    runs = {key(d["R"], d["ttl"]): d for d in (json.loads(Path(p).read_text()) for p in run_paths)}
    iv = pred["intervals"]
    res = {}
    for k, d in sorted(runs.items()):
        lo, hi = iv[k]
        res[k] = dict(p99=d["p99"], interval=[lo, hi], valid=d["valid"], passed=d["valid"] and lo <= d["p99"] <= hi)
    if {"R8_T10", "R8_T0"} <= runs.keys():
        r = runs["R8_T10"]["p99"] / runs["R8_T0"]["p99"]
        lo, hi = iv["ratio"]
        res["ratio"] = dict(value=r, interval=[lo, hi], nontrivial=lo > 1, passed=lo <= r <= hi)
    print(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("predict")
    s.add_argument("--out", required=True)
    s = sub.add_parser("run")
    s.add_argument("--R", type=int, required=True)
    s.add_argument("--ttl", type=float, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("check")
    s.add_argument("pred")
    s.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "predict":
        predict(a.out)
    elif a.cmd == "run":
        run(a.R, a.ttl, a.out, a.seed)
    else:
        check(a.pred, a.runs)


if __name__ == "__main__":
    main()
