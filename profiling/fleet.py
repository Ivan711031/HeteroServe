#!/usr/bin/env python3
"""多卡分流比較：負載產生器自己當路由器，把 Poisson 請求依策略分給好幾個 vLLM（沒有額外的轉送）。

用來回答「baseline 對 baseline + LP 分流」（docs/model.md 第 6 節 Q3 的簡化版）。
路由的決定在送出前做完，跟負載產生器同一個行程，所以各策略之間唯一的差別就是選哪一台。

策略（--policy）：
  rr        所有 backend 輪流（不看卡型、不看請求），baseline
  weighted  依卡型速度加權隨機：卡型 g 的每一台拿到的比例 ∝ plan["type_weight"][g]（不看請求）
  lp        類別 c（= 輸入長度）以機率 plan["x"][g][c] 選卡型 g，同卡型內均勻隨機（docs/model.md 5.5）
  p2c       隨機挑兩台，選進行中請求較少的（Ray Serve 預設路由器的作法，但這裡的請求數是即時、準確的）

--plan 是 analysis/fleet_plan.py 產生的 JSON（type_weight、x、classes）。
--backend TYPE=URL 可以重複，例如 --backend rtx5060=http://10.0.0.1:30801 --backend rtx4090=http://10.0.0.3:30801。

類別與到達：Poisson，平均 --rate req/s，類別依 plan["classes"]（in, out, weight，Azure conv trace 的組成）。
--duration 秒之後不再送新請求；再等最多 --grace 秒，還沒完成的取消，記成失敗（error="cancelled"）。

輸出（以 --out results/x.csv 為例）：
  x.csv          每筆請求一列（多了 backend、gpu_type 兩欄）
  x_metrics.csv  各 backend 的 /metrics 時間序列（backend 欄區分）
  x_meta.json    指令、策略、plan、backend（只記卡型與序號，不記位址）
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import random
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent))
from sweep import METRICS, get_json, make_connector, one_request, sample_metrics, utc_now  # noqa: E402

FIELDS = ["policy", "rate", "req_idx", "sched_s", "lag_s", "in_len", "out_len", "backend", "gpu_type",
          "ok", "ttft_s", "tpot_s", "e2e_s", "out_tokens", "start_ts", "error"]


class Router:
    def __init__(self, policy: str, types: list[str], plan: dict, rng: random.Random):
        self.policy, self.types, self.rng = policy, types, rng
        self.inflight = [0] * len(types)
        self.rr = 0
        self.by_type: dict[str, list[int]] = {}
        for k, g in enumerate(types):
            self.by_type.setdefault(g, []).append(k)
        missing = [g for g in self.by_type if g not in plan["type_weight"]]
        if missing:
            raise SystemExit(f"plan 沒有這些卡型：{missing}")
        self.w = [plan["type_weight"][g] for g in types]
        self.x = plan["x"]  # {type: {in_len(str): 比例}}

    def pick(self, in_len: int) -> int:
        if self.policy == "rr":
            k = self.rr % len(self.types)
            self.rr += 1
            return k
        if self.policy == "weighted":
            return self.rng.choices(range(len(self.types)), self.w)[0]
        if self.policy == "lp":
            gs = list(self.by_type)
            probs = [self.x[g][str(in_len)] for g in gs]
            g = self.rng.choices(gs, probs)[0]
            return self.rng.choice(self.by_type[g])
        if self.policy == "p2c":
            a, b = self.rng.sample(range(len(self.types)), 2)
            if self.inflight[a] == self.inflight[b]:
                return self.rng.choice((a, b))
            return a if self.inflight[a] < self.inflight[b] else b
        raise ValueError(self.policy)


def poisson(rate, classes, duration, rng):
    out, t = [], rng.expovariate(rate)
    weights = [w for _, _, w in classes]
    while t < duration:
        i, o, _ = rng.choices(classes, weights)[0]
        out.append((t, i, o))
        t += rng.expovariate(rate)
    return out


async def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", action="append", required=True, help="TYPE=URL，可重複")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--policy", required=True, choices=["rr", "weighted", "lp", "p2c"])
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--grace", type=float, default=60)
    ap.add_argument("--metrics-interval", type=float, default=2.0)
    ap.add_argument("--vocab-hi", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0, help="到達與類別用這個種子；各策略用同一個，請求序列就相同")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    types, urls = zip(*(b.split("=", 1) for b in args.backend))
    plan = json.loads(Path(args.plan).read_text())
    classes = [tuple(c) for c in plan["classes"]]
    arrivals = poisson(args.rate, classes, args.duration, random.Random(args.seed))
    router = Router(args.policy, list(types), plan, random.Random(args.seed + 1))
    random.seed(args.seed + 2)  # prompt 內容（sweep.one_request 用全域 random）

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out.with_name(out.stem + "_meta.json")
    async with aiohttp.ClientSession(connector=make_connector()) as session:
        models = [(await get_json(session, f"{u}/v1/models"))["data"][0]["id"] for u in urls]
        if len(set(models)) != 1:
            raise SystemExit(f"backend 的模型不一樣：{models}")
        model = models[0]
        meta = dict(date_utc_start=utc_now(), policy=args.policy, rate=args.rate, duration=args.duration,
                    grace=args.grace, seed=args.seed, backends=[f"{k}:{g}" for k, g in enumerate(types)],
                    plan=plan, model=model, n_requests=len(arrivals), python=platform.python_version())
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"policy={args.policy} rate={args.rate} n={len(arrivals)} backends={list(types)}", flush=True)
        for u in urls:  # 暖機
            await one_request(session, u, model, 32, 8, args.vocab_hi, 60)

        stop = asyncio.Event()
        samplers = [asyncio.create_task(sample_metrics(session, u, args.metrics_interval, stop)) for u in urls]
        f = open(out, "w", newline="")
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        t0 = time.perf_counter()
        meta["t0_epoch"] = time.time()
        pending: dict[int, dict] = {}
        n_written = [0]

        async def fire(k, t, in_len, out_len):
            await asyncio.sleep(max(0.0, t0 + t - time.perf_counter()))
            lag = time.perf_counter() - (t0 + t)
            b = router.pick(in_len)
            row = dict(policy=args.policy, rate=args.rate, req_idx=k, sched_s=round(t, 6), lag_s=round(lag, 6),
                       in_len=in_len, out_len=out_len, backend=b, gpu_type=types[b], start_ts=time.time())
            pending[k] = row
            router.inflight[b] += 1
            try:
                res = await one_request(session, urls[b], model, in_len, out_len, args.vocab_hi, 3600)
            finally:
                router.inflight[b] -= 1
            del pending[k]
            writer.writerow({**row, **res})
            n_written[0] += 1

        tasks = [asyncio.create_task(fire(k, *a)) for k, a in enumerate(arrivals)]
        done, rest = await asyncio.wait(tasks, timeout=args.duration + args.grace)
        for tk in rest:
            tk.cancel()
        await asyncio.gather(*rest, return_exceptions=True)
        for row in pending.values():  # 送出了但被取消的
            writer.writerow({**row, "ok": 0, "error": "cancelled"})
        n_unsent = len(arrivals) - n_written[0] - len(pending)  # 到最後都還沒送出的（正常是 0）
        f.close()
        stop.set()
        samples = [await s for s in samplers]
        meta.update(date_utc_end=utc_now(), n_cancelled=len(pending), n_unsent=n_unsent)
        with open(out.with_name(out.stem + "_metrics.csv"), "w", newline="") as mf:
            mw = csv.DictWriter(mf, fieldnames=["backend", "t", *METRICS], restval="")
            mw.writeheader()
            for k, ss in enumerate(samples):
                mw.writerows({"backend": k, **s} for s in ss)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"done → {out}（取消 {meta['n_cancelled']} 筆）", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
