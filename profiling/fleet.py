#!/usr/bin/env python3
"""多卡分流比較：負載產生器自己當路由器，把 Poisson 請求依策略分給好幾個 vLLM（沒有額外的轉送）。

用來回答「baseline 對 baseline + LP 分流」（docs/model.md 第 6 節 Q3 的簡化版）。
路由的決定在送出前做完，跟負載產生器同一個行程，所以各策略之間唯一的差別就是選哪一台。

策略（--policy）：
  rr        所有 backend 輪流（不看卡型、不看請求），baseline
  weighted  依卡型速度加權隨機：卡型 g 的每一台拿到的比例 ∝ plan["type_weight"][g]（不看請求）
  lp        類別 c（= 輸入長度）以機率 plan["x"][g][c] 選卡型 g，同卡型內均勻隨機（docs/model.md 5.5）
  lp_admit  HackMD 12/06「Static LP - Threshold + Admission Control」：先依這個速率解含退回的 LP
            （analysis/upper_bound.solve_admission；plan 要由 --capacity 產生），類別 c 以機率 reject[c] 直接退回
            （不送出，記成 error="rejected"），其餘照 x 選卡型。--admit-weight：requests（HackMD 的目標）、
            tokens（token goodput）、fair（每類退回同樣比例）。
  p2c       隨機挑兩台，選進行中請求較少的（Ray Serve 預設路由器的作法，但這裡的請求數是即時、準確的）
  hetero    第二階段（serving/policy.py）：LP 選卡型 + 跨池溢流（遲滯、截止時間檢查）+ 池內 token 級 P2C + token 預算閘門
            （滿了就在負載產生器裡排隊，不丟請求）。--profile 給每個卡型的 prefill 速度與 token 預算。
  lp、lp_admit 選好卡型後，同卡型內用 --intra 選一台：random（預設，docs/model.md 5.5）、rr、p2c（HackMD「同卡型之下
            一樣遍歷 Round-Robin 與 Ray Serve 各種內建設定」）。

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
from collections import deque
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent))
from sweep import METRICS, get_json, make_connector, one_request, sample_metrics, utc_now  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))
sys.path.insert(0, str(Path(__file__).parents[1] / "serving"))
from policy import HeteroPolicy, TypeProfile  # noqa: E402

# hetero 的預設：prefill 速度 = 5060 c=1 時 3072 token / 272 ms，4090 約快 3.8 倍；預算 = KV token 的 75%（HackMD 2.3）
DEFAULT_PROFILE = {"rtx5060": (11300, 62208), "rtx4090": (43000, 446640)}

FIELDS = ["policy", "rate", "req_idx", "sched_s", "lag_s", "gate_s", "in_len", "out_len", "backend", "gpu_type",
          "ok", "ttft_s", "tpot_s", "e2e_s", "out_tokens", "start_ts", "error"]


class Router:
    def __init__(self, policy: str, types: list[str], plan: dict, rng: random.Random, intra="random",
                 rate: float | None = None, admit_weight="requests"):
        self.policy, self.types, self.rng, self.intra = policy, types, rng, intra
        self.inflight = [0] * len(types)
        self.rr = 0
        self.rr_type: dict[str, int] = {}
        self.by_type: dict[str, list[int]] = {}
        for k, g in enumerate(types):
            self.by_type.setdefault(g, []).append(k)
        missing = [g for g in self.by_type if g not in plan["type_weight"]]
        if missing:
            raise SystemExit(f"plan 沒有這些卡型：{missing}")
        self.w = [plan["type_weight"][g] for g in types]
        self.x = plan["x"]  # {type: {in_len(str): 比例}}
        self.reject: dict[str, float] = {}
        have = {g: len(ks) for g, ks in self.by_type.items()}
        if "n" in plan and policy == "lp_admit" and have != plan["n"]:
            raise SystemExit(f"backend 的卡數 {have} 跟 plan 的 n {plan['n']} 不一樣（lp_admit 的 LP 用 plan 的 n）")
        if policy == "lp_admit":
            self.x, self.reject = admission_plan(plan, rate, admit_weight)

    def within(self, g: str) -> int:
        """同卡型內選一台（--intra）。"""
        ks = self.by_type[g]
        if self.intra == "rr":
            k = self.rr_type.get(g, 0)
            self.rr_type[g] = k + 1
            return ks[k % len(ks)]
        if self.intra == "p2c" and len(ks) > 1:
            a, b = self.rng.sample(ks, 2)
            return self.rng.choice((a, b)) if self.inflight[a] == self.inflight[b] else \
                (a if self.inflight[a] < self.inflight[b] else b)
        return self.rng.choice(ks)

    def pick(self, in_len: int) -> int | None:
        """回傳 backend 的編號；None = 退回（只有 lp_admit）。"""
        if self.policy == "rr":
            k = self.rr % len(self.types)
            self.rr += 1
            return k
        if self.policy == "weighted":
            return self.rng.choices(range(len(self.types)), self.w)[0]
        if self.policy in ("lp", "lp_admit"):
            if self.rng.random() < self.reject.get(str(in_len), 0.0):
                return None
            gs = list(self.by_type)
            probs = [self.x[g][str(in_len)] for g in gs]
            return self.within(self.rng.choices(gs, probs)[0])
        if self.policy == "p2c":
            a, b = self.rng.sample(range(len(self.types)), 2)
            if self.inflight[a] == self.inflight[b]:
                return self.rng.choice((a, b))
            return a if self.inflight[a] < self.inflight[b] else b
        raise ValueError(self.policy)


def admission_plan(plan: dict, rate: float, weight: str) -> tuple[dict, dict]:
    """在這個總速率下解含退回的 LP（HackMD 12/06 第 1.2 節）。回傳 (x, reject)，格式同 plan["x"]。"""
    import numpy as np
    import upper_bound as U
    if "cap" not in plan:
        raise SystemExit("lp_admit 要用 analysis/fleet_plan.py --capacity 產生的 plan（要有 cap、p、n）")
    types, grid = list(plan["cap"]), plan["in_grid"]
    cap = np.array([[plan["cap"][g][str(b)] for b in grid] for g in types])
    n = [plan["n"][g] for g in types]
    lam = rate * np.array(plan["p"])
    if weight == "fair":
        x, rej = U.fair_admission(cap, n, lam)
    else:
        tokens = None
        if weight == "tokens":  # 每類的平均 token 數（輸入 + 輸出）
            tok = {b: [0.0, 0.0] for b in grid}
            for i, o, w in plan["classes"]:
                tok[i][0] += w * (i + o)
                tok[i][1] += w
            tokens = [tok[b][0] / tok[b][1] for b in grid]
        x, rej = U.solve_admission(cap, n, lam, tokens)
    xs = {g: {str(b): float(x[k, j]) for j, b in enumerate(grid)} for k, g in enumerate(types)}
    # 沒被退回的部分重新正規化成「送出的請求怎麼分」
    for j, b in enumerate(grid):
        s = sum(xs[g][str(b)] for g in types)
        for g in types:
            xs[g][str(b)] = xs[g][str(b)] / s if s > 0 else 1.0 / len(types)
    return xs, {str(b): float(rej[j]) for j, b in enumerate(grid)}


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
    ap.add_argument("--policy", required=True, choices=["rr", "weighted", "lp", "lp_admit", "p2c", "hetero"])
    ap.add_argument("--intra", default="random", choices=["random", "rr", "p2c"], help="lp、lp_admit 的同卡型選法")
    ap.add_argument("--admit-weight", default="requests", choices=["requests", "tokens", "fair"])
    ap.add_argument("--profile", help="hetero：TYPE=prefill_tps:budget_tokens,...（預設見 DEFAULT_PROFILE）")
    ap.add_argument("--deadline", type=float, help="hetero：溢流的截止時間檢查（秒，通常 = SLO 的 TTFT）")
    ap.add_argument("--hi", type=float, default=0.8)
    ap.add_argument("--lo", type=float, default=0.4)
    ap.add_argument("--no-spill", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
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
    router = Router(args.policy, list(types), plan, random.Random(args.seed + 1), args.intra, args.rate,
                    args.admit_weight)
    random.seed(args.seed + 2)  # prompt 內容（sweep.one_request 用全域 random）
    hp = None
    if args.policy == "hetero":
        prof = dict(DEFAULT_PROFILE)
        if args.profile:
            prof.update({k: tuple(float(x) for x in v.split(":")) for k, v in (s.split("=") for s in args.profile.split(","))})
        grid = sorted({int(i) for g in plan["x"] for i in plan["x"][g]})
        out_w = {b: [0.0, 0.0] for b in grid}
        for i, o, w in classes:
            b = min(grid, key=lambda v: abs(i - v))
            out_w[b][0] += w * o
            out_w[b][1] += w
        hp = HeteroPolicy(plan["x"], grid, {g: TypeProfile(*prof[g]) for g in set(types)},
                          {b: s / n for b, (s, n) in out_w.items() if n}, hi=args.hi, lo=args.lo,
                          deadline=args.deadline, spill=not args.no_spill, gate=not args.no_gate,
                          rng=random.Random(args.seed + 3), upper=plan.get("bucket_upper"))
        hp.set_replicas({str(k): g for k, g in enumerate(types)})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out.with_name(out.stem + "_meta.json")
    async with aiohttp.ClientSession(connector=make_connector()) as session:
        models = [(await get_json(session, f"{u}/v1/models"))["data"][0]["id"] for u in urls]
        if len(set(models)) != 1:
            raise SystemExit(f"backend 的模型不一樣：{models}")
        model = models[0]
        meta = dict(date_utc_start=utc_now(), policy=args.policy, intra=args.intra, admit_weight=args.admit_weight,
                    reject=router.reject, rate=args.rate, duration=args.duration,
                    hetero=None if hp is None else dict(hi=args.hi, lo=args.lo, deadline=args.deadline,
                                                        spill=not args.no_spill, gate=not args.no_gate,
                                                        profile={g: vars(p) for g, p in hp.prof.items()}),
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

        freed = asyncio.Condition()
        gate_q: dict[str, deque] = {}  # 每個主卡型一條先到先服務的等待隊伍（長請求不會一直被短請求插隊）
        n_gated = [0]

        async def pick_hetero(k, in_len):
            g = hp.primary(in_len)  # 每筆只抽一次主卡型
            q = gate_q.setdefault(g, deque())
            async with freed:
                q.append(k)
                waited = False
                try:
                    while q[0] != k or (r := hp.choose(in_len, g)) is None:  # 2.4：輪到自己而且有卡收才走
                        waited = True
                        await freed.wait()
                    hp.on_routed(k, r, in_len)
                    return int(r)
                finally:
                    q.remove(k)  # 被取消時也要離開隊伍
                    n_gated[0] += waited
                    freed.notify_all()  # 換下一個試

        async def fire(k, t, in_len, out_len):
            await asyncio.sleep(max(0.0, t0 + t - time.perf_counter()))
            lag = time.perf_counter() - (t0 + t)
            # 先登記：在閘門等的時候被取消（超過 duration + grace），也會記成 cancelled，不會從結果裡消失
            row = pending[k] = dict(policy=args.policy, rate=args.rate, req_idx=k, sched_s=round(t, 6),
                                    lag_s=round(lag, 6), gate_s=0.0, in_len=in_len, out_len=out_len, backend=-1,
                                    gpu_type="gate", start_ts=time.time())
            b = await pick_hetero(k, in_len) if hp else router.pick(in_len)
            gate_wait = time.perf_counter() - (t0 + t) - lag
            row.update(gate_s=round(gate_wait, 6), backend=-1 if b is None else b,
                       gpu_type="rejected" if b is None else types[b])
            if b is None:  # lp_admit 退回：不送出（等於 HTTP 429）
                del pending[k]
                writer.writerow({**row, "ok": 0, "error": "rejected"})
                n_written[0] += 1
                return
            router.inflight[b] += 1
            try:
                res = await one_request(session, urls[b], model, in_len, out_len, args.vocab_hi, 3600)
                if hp:  # 在路由器排隊的時間算進 TTFT 與 E2E（使用者看到的延遲）；start_ts 用到達的時間
                    res = {**res, "start_ts": row["start_ts"]}
                    if res.get("ok"):
                        res.update(ttft_s=res["ttft_s"] + gate_wait, e2e_s=res["e2e_s"] + gate_wait)
            finally:
                router.inflight[b] -= 1
                if hp:
                    async with freed:
                        hp.on_done(k)
                        freed.notify_all()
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
        meta.update(date_utc_end=utc_now(), n_cancelled=len(pending), n_unsent=n_unsent,
                    hetero_stats=None if hp is None else {**hp.stats, "gated_requests": n_gated[0]})
        with open(out.with_name(out.stem + "_metrics.csv"), "w", newline="") as mf:
            mw = csv.DictWriter(mf, fieldnames=["backend", "t", *METRICS], restval="")
            mw.writeheader()
            for k, ss in enumerate(samples):
                mw.writerows({"backend": k, **s} for s in ss)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"done → {out}（取消 {meta['n_cancelled']} 筆）", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
