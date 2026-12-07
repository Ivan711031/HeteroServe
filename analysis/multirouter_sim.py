#!/usr/bin/env python3
"""docs/router.md 第 11 節（R-P5）：R 個路由器各自用 serving/policy.py 的 HeteroPolicy，估計每台 replica 的 in-flight token。

模型（離散事件）：
  - N 台同型的 replica，服務時間跟負載無關（M/G/∞：每筆在 replica 上停留 S 秒，指數分佈，平均 mean_s），
    每筆請求 tokens 個 token（全部一樣），所以誤差只來自「誰知道什麼」。
  - 總到達率 lam（Poisson），每筆隨機交給 R 個路由器之一。
  - 每台 replica 每 T 秒回報一次自己的 in-flight（record_routing_stats），回報立刻送到所有路由器。
四種估計：
  local     只用自己送出／完成的（HackMD 2.2 的作法）
  snapshot  只用最近的回報
  hybrid    回報 + 回報之後自己的變動（policy.observe）
  oracle    每次都知道真值
  shard     只用自己的（同 local），但每個路由器的預算 = 預算 / R（不用溝通就保證總和不超過預算）
兩個實驗：
  error     不開閘門、輕負載：每筆到達時，記下該路由器對每台 replica 的估計 − 真值（token）
  gate      開閘門（每台預算 budget token）、重負載：記下每台 replica 真正的 in-flight 最多是預算的幾倍，
            以及請求在路由器裡等的時間（閘門的代價）
用法：python analysis/multirouter_sim.py [--seed 0]
"""
from __future__ import annotations

import argparse
import heapq
import math
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "serving"))
from policy import HeteroPolicy, TypeProfile  # noqa: E402

IN, OUT = 256, 64
TOK = IN + OUT


def simulate(est: str, R: int, N: int, lam: float, mean_s: float, T: float, horizon: float, gate: bool,
             budget: float, seed: int) -> dict:
    rng = random.Random(seed)
    reps = [f"r{j}" for j in range(N)]
    pols = []
    for k in range(R):
        b = budget / R if est == "shard" else budget
        p = HeteroPolicy({"g": {str(IN): 1.0}}, [IN], {"g": TypeProfile(prefill_tps=1e12, budget_tokens=b, alpha=0)},
                         {IN: OUT}, spill=False, gate=gate, rng=random.Random(seed * 1000 + k))
        p.set_replicas({r: "g" for r in reps})
        pols.append(p)
    true = {r: 0 for r in reps}  # in-flight 筆數
    snap = {r: (0, 0.0) for r in reps}  # 最近一次回報 (筆數, 時間)
    queues = [deque() for _ in range(R)]  # 閘門關著時，各路由器自己排隊
    ev = []  # (時間, 序號, 種類, 資料)
    seq = 0

    def push(t, kind, data):
        nonlocal seq
        heapq.heappush(ev, (t, seq, kind, data))
        seq += 1

    push(rng.expovariate(lam), "arr", None)
    for j, r in enumerate(reps):
        push(T * (j + 1) / N, "rep", r)  # 各 replica 的回報時間錯開
    errs, peak, over_t, last_t, waits, arrived = [], {r: 0 for r in reps}, 0.0, 0.0, [], {}
    rid = 0

    def refresh(p, now):
        if est == "snapshot":
            for r in reps:
                p.observe(r, snap[r][0] * TOK, snap[r][0] * IN, snap[r][0], now)
        elif est == "oracle":
            for r in reps:
                p.observe(r, true[r] * TOK, true[r] * IN, true[r], now)

    def dispatch(k, req, now):
        p = pols[k]
        refresh(p, now)
        r = p.choose(IN)
        if r is None:
            return False
        p.on_routed(req, r, IN, t=now)
        if arrived.get(req, 0) > horizon * 0.1:
            waits.append(now - arrived[req])
        true[r] += 1
        peak[r] = max(peak[r], true[r])
        push(now + rng.expovariate(1 / mean_s), "dep", (k, req, r))
        return True

    while ev:
        now, _, kind, data = heapq.heappop(ev)
        if now > horizon:
            break
        if gate:  # 超過預算的時間比例
            if any(true[r] * TOK > 1.2 * budget for r in reps):
                over_t += now - last_t
            last_t = now
        if kind == "arr":
            push(now + rng.expovariate(lam), "arr", None)
            k = rng.randrange(R)
            if now > horizon * 0.1 and not gate:  # 去掉開頭的暖機
                p = pols[k]
                refresh(p, now)
                errs.extend(p.load[r].tokens - true[r] * TOK for r in reps)
            rid += 1
            arrived[rid] = now
            if queues[k] or not dispatch(k, rid, now):
                queues[k].append(rid)
        elif kind == "dep":
            k, req, r = data
            true[r] -= 1
            pols[k].on_done(req, t=now)
            while queues[k] and dispatch(k, queues[k][0], now):
                queues[k].popleft()
        else:  # 回報
            r = data
            snap[r] = (true[r], now)
            if est == "hybrid":
                for p in pols:
                    p.observe(r, true[r] * TOK, true[r] * IN, true[r], now)
            push(now + T, "rep", r)
            for k in range(R):  # 新資訊可能讓閘門打開
                while queues[k] and dispatch(k, queues[k][0], now):
                    queues[k].popleft()
    e = np.array(errs, float)
    w = np.array(waits, float)
    return dict(err_mean=float(e.mean()) if e.size else math.nan, err_std=float(e.std()) if e.size else math.nan,
                peak_over_budget=max(peak.values()) * TOK / budget, frac_time_over_1p2=over_t / horizon,
                wait_mean=float(w.mean()) if w.size else math.nan,
                wait_p99=float(np.percentile(w, 99)) if w.size else math.nan)


def predicted_std(lam_j: float, R: int, T: float, mean_s: float) -> float:
    """hybrid 誤差的標準差（token）：M/G/∞、指數服務時間、回報年齡 a ~ U(0, T)。
    Var(a) = 2 λ' ∫_0^a P(S>u) du = 2 λ' mean_s (1 − e^{−a/mean_s})，λ' = λ_j (R−1)/R。"""
    lp = lam_j * (R - 1) / R
    avg = mean_s * (1 - mean_s / T * (1 - math.exp(-T / mean_s)))  # E_a[mean_s(1 − e^{−a/mean_s})]
    return TOK * math.sqrt(2 * lp * avg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    N, mean_s = 8, 2.0
    print("== error：不開閘門，每台 λ_j = 2 req/s（in-flight 平均 4 筆），R = 4")
    lam = 2.0 * N
    for T in (0.5, 1.0, 2.0):
        row = {e: simulate(e, 4, N, lam, mean_s, T, 2000, False, 1e12, args.seed) for e in ("local", "snapshot", "hybrid", "oracle")}
        pred = predicted_std(lam / N, 4, T, mean_s)
        print(f"T={T:3g}s  " + "  ".join(f"{e}: mean {v['err_mean']:7.0f} std {v['err_std']:6.0f}" for e, v in row.items())
              + f"  | hybrid 預測 std {pred:6.0f}，實測/預測 = {row['hybrid']['err_std'] / pred:.2f}")
    budget = 4 * TOK
    for load in (0.8, 1.1):
        lam = load * N * 4 / mean_s
        print(f"== gate：預算 = 4 筆的 token，到達率 = {load} × N × 4 / mean_s（1.1 時閘門一定會擋）")
        for R in (1, 4):
            for e in (("local", "oracle") if R == 1 else ("local", "hybrid", "shard", "oracle")):
                v = simulate(e, R, N, lam, mean_s, 1.0, 2000, True, budget, args.seed)
                print(f"  R={R} {e:8s} in-flight 最多 = 預算 × {v['peak_over_budget']:.2f}，超過 1.2 倍預算的時間 "
                      f"{v['frac_time_over_1p2']:.3f}，在路由器等的時間 平均 {v['wait_mean']:.3f} s、p99 {v['wait_p99']:.3f} s")


if __name__ == "__main__":
    main()
