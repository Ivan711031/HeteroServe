#!/usr/bin/env python3
"""產生 profiling/fleet.py 的分流計畫（JSON）：用實測的飽和吞吐量 ν̂ 解 LP（analysis/upper_bound.py）。

- 類別 = 輸入長度格點；同一格點內的輸出依 Azure conv trace 的組成合併（merge_classes，docs/model.md 5.1）。
- type_weight[g] = 卡型 g 的一台處理一個「平均請求」的速度 1/L_g（weighted 策略用，等於 Λ_pool 的分法）。
- x[g][in] = LP 的解：輸入長度 in 的請求送到卡型 g 的比例（lp 策略用）。
- 也印出 Λ_RR、Λ_pool、Λ_P2C 上界、Λ*（都是 ν 上的穩定門檻，不是 SLO 下的容量）。

這是 μ 還沒量之前的暫代：用 ν 而不是 SLO 容量 μ，所以 LP 的解只保證「不過載」，不保證 SLO。

用法：
  python analysis/fleet_plan.py --nu results/profiling/<run>/nu_merged_both_gpus.txt --n rtx5060=2,rtx4090=1 \
      --out results/fleet/plan_2x5060_1x4090.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import upper_bound as U  # noqa: E402

# Azure conv trace（docs/model.md 5.1）：輸入格點的比例，與各格點內輸出 64 / 256 / 1024 的比例
P_IN = {128: 0.141, 512: 0.263, 1024: 0.428, 2048: 0.057, 3072: 0.111}
MIX = {128: (0.55, 0.45, 0.0), 512: (0.98, 0.02, 0.0), 1024: (0.17, 0.82, 0.01),
       2048: (0.96, 0.04, 0.0), 3072: (0.95, 0.05, 0.0)}
OUTS = (64, 256, 1024)
TYPES = ("rtx5060", "rtx4090")  # nu_merged 檔案的欄位順序


def read_nu(path: str) -> dict[tuple[int, int], tuple[float, float]]:
    nu = {}
    for line in open(path):
        m = re.match(r"\((\d+), (\d+)\)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            nu[(int(m[1]), int(m[2]))] = (float(m[3]), float(m[4]))
    return nu


def build(nu, n: dict[str, int]) -> dict:
    caps, ps, grp, classes = [], [], [], []
    for j, i in enumerate(P_IN):
        for o, q in zip(OUTS, MIX[i]):
            caps.append(nu[(i, o)])
            ps.append(P_IN[i] * q)
            grp.append(j)
            if q > 0:
                classes.append([i, o, round(P_IN[i] * q, 5)])
    cap = np.array(caps).T  # 2 × 15
    cap_m, p_m = U.merge_classes(cap, ps, grp)
    types = [g for g in TYPES if n.get(g, 0) > 0]
    rows = [TYPES.index(g) for g in types]
    cap_m, nn = cap_m[rows], [n[g] for g in types]
    lam, x = U.solve(cap_m, nn, p_m)
    w = 1.0 / U.per_replica_time(cap_m, p_m)
    return dict(
        source="nu", n=dict(zip(types, nn)), classes=classes,
        type_weight={g: round(float(w[k]), 4) for k, g in enumerate(types)},
        x={g: {str(i): round(float(x[k, j]), 4) for j, i in enumerate(P_IN)} for k, g in enumerate(types)},
        cap_merged={g: {str(i): round(float(cap_m[k, j]), 3) for j, i in enumerate(P_IN)} for k, g in enumerate(types)},
        bounds=dict(rr=round(U.round_robin(cap_m, nn, p_m), 2), pool=round(U.pooled(cap_m, nn, p_m), 2),
                    p2c=round(U.p2c_bound(cap_m, nn, p_m), 2), lp=round(float(lam), 2)),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nu", required=True)
    ap.add_argument("--n", required=True, help="例如 rtx5060=2,rtx4090=1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    n = {k: int(v) for k, v in (s.split("=") for s in args.n.split(","))}
    plan = build(read_nu(args.nu), n)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({k: plan[k] for k in ("type_weight", "x", "bounds")}, indent=1))


if __name__ == "__main__":
    main()
