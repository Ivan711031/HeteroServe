#!/usr/bin/env python3
"""產生 profiling/fleet.py 的分流計畫（JSON）：用實測的飽和吞吐量 ν̂ 解 LP（analysis/upper_bound.py）。

- 類別 = 輸入長度格點；同一格點內的輸出依 Azure conv trace 的組成合併（merge_classes，docs/model.md 5.1）。
- type_weight[g] = 卡型 g 的一台處理一個「平均請求」的速度 1/L_g（weighted 策略用，等於 Λ_pool 的分法）。
- x[g][in] = LP 的解：輸入長度 in 的請求送到卡型 g 的比例（lp 策略用）。
- 也印出 Λ_RR、Λ_pool、Λ_P2C 上界、Λ*（都是 ν 上的穩定門檻，不是 SLO 下的容量）。

--nu 是 μ 還沒量之前的暫代：用 ν 而不是 SLO 容量 μ，所以 LP 的解只保證「不過載」，不保證 SLO。
--capacity 用 profiling/capacity.py 量的 SLO 容量 C（HackMD 12/06 第 1.1 節），類別 = HackMD 的長度分桶（D20）：
  - x = 不退回的 LP 解（HackMD「Static LP - Threshold Only」）；Λ_max = 它的最大總速率；
  - order = 依比較優勢 r_i = C_4090,i / C_5060,i 由大到小排的分桶。兩種卡時最佳解是在這個順序上切一刀
    （docs/model.md 附錄 A）；r 隨長度單調遞增時才等於 HackMD 說的「單一長度門檻」，plan 裡的 monotone 欄位記錄是否如此。
  - 含退回的 LP（Threshold + Admission）跟速率有關，profiling/fleet.py 在跑的時候依 cap、n、p 現解。
  - --sessions（多輪對話，HackMD 2.3）：λ_i 改用 ShareGPT 每一輪 prompt 長度的分桶比例（HackMD 1.2「直接在現有資料集
    上統計」），每個分桶一個類別、輸出 = 該分桶的平均回答長度；C 仍是 Azure 輸出組成下量的（HackMD 1.2 先不考慮輸出長度）。

用法：
  python analysis/fleet_plan.py --nu results/profiling/<run>/nu_merged_both_gpus.txt --n rtx5060=2,rtx4090=1 \
      --out results/fleet/plan_2x5060_1x4090.json
  python analysis/fleet_plan.py --capacity results/capacity/<5060>/capacity.json,results/capacity/<4090>/capacity.json \
      --slo strict --n rtx5060=12,rtx4090=3 [--nu <nu_merged>] --out results/fleet/plan_strict_12x5060_3x4090.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import estimate as E  # noqa: E402
import upper_bound as U  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "serving"))
from policy import bucket_of  # noqa: E402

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


def build_from_capacity(files: list[str], slo: str, n: dict[str, int], allow_censored=False,
                        nu_weights: dict[str, float] | None = None, sessions: list | None = None) -> dict:
    """capacity.json（每種卡一個）→ plan。C 只是下界（censored）或沒收斂時拒絕，除非 allow_censored。
    nu_weights：weighted 策略改用 ν 的速度比（docs/model.md 10.3 的 S3：不看 SLO 的速度加權當對照組）。"""
    caps = {}
    for f in files:
        d = json.loads(Path(f).read_text())
        caps[d["gpu"]] = d
    types = [g for g in TYPES if n.get(g, 0) > 0 and g in caps] + \
            [g for g in caps if g not in TYPES and n.get(g, 0) > 0]
    missing = [g for g in n if n[g] > 0 and g not in caps]
    if missing:
        raise SystemExit(f"沒有這些卡型的 capacity.json：{missing}")
    buckets = sorted(int(b) for b in caps[types[0]]["buckets"])
    classes, p = [], []
    for b in buckets:
        cl = caps[types[0]]["buckets"][str(b)]["classes"]
        tot = sum(w for _, _, w in cl)
        p.append(tot)
        classes += [[i, o, w] for i, o, w in cl]
    total = sum(p)
    p = np.array(p, float) / total
    classes = [[i, o, round(w / total, 5)] for i, o, w in classes]
    upper = [next(hi for hi, rep in E.BUCKETS if rep == b) for b in buckets]
    if sessions:  # 每一輪的 prompt = 前面所有輪的 u + a + 這輪的 u
        cnt = {b: [0, 0] for b in buckets}
        for sess in sessions:
            ctx = 0
            for u, a in sess:
                c = cnt[bucket_of(ctx + u, buckets, upper)]
                c[0], c[1] = c[0] + 1, c[1] + a
                ctx += u + a
        tot = sum(c for c, _ in cnt.values())
        p = np.array([cnt[b][0] / tot for b in buckets])
        classes = [[b, round(cnt[b][1] / cnt[b][0]) if cnt[b][0] else 0, round(cnt[b][0] / tot, 5)] for b in buckets]
    cap = np.zeros((len(types), len(buckets)))
    for k, g in enumerate(types):
        for j, b in enumerate(buckets):
            c = caps[g]["buckets"][str(b)]["capacity"][slo]
            if (c["censored"] or not c.get("converged", True)) and not allow_censored:
                raise SystemExit(f"{g} 分桶 {b} 的 C 只是下界或沒收斂（{c}），要再補量")
            cap[k, j] = c["C"] or 0.0
    nn = [n[g] for g in types]
    lam, x = U.solve(cap, nn, p)
    w = 1.0 / U.per_replica_time(cap, p)
    plan = dict(source=f"capacity:{slo}", n=dict(zip(types, nn)), classes=classes, in_grid=buckets,
                p=[round(float(v), 5) for v in p],
                cap={g: {str(b): float(cap[k, j]) for j, b in enumerate(buckets)} for k, g in enumerate(types)},
                type_weight=nu_weights or {g: round(float(w[k]), 4) for k, g in enumerate(types)},
                type_weight_source="nu" if nu_weights else f"capacity:{slo}",
                x={g: {str(b): round(float(x[k, j]), 4) for j, b in enumerate(buckets)} for k, g in enumerate(types)},
                bucket_upper=upper, workload="sessions" if sessions else "azure_conv",
                bounds=dict(rr=round(U.round_robin(cap, nn, p), 3), pool=round(U.pooled(cap, nn, p), 3),
                            p2c=round(U.p2c_bound(cap, nn, p), 3), lp=round(float(lam), 3)))
    if len(types) == 2:  # 比較優勢 r = C_大 / C_小；小卡 C = 0 時 r = ∞（docs/model.md 10.3 S1）
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(cap[0] > 0, cap[1] / np.where(cap[0] > 0, cap[0], 1), np.inf)
        plan["ratio"] = {str(b): (round(float(v), 3) if np.isfinite(v) else "inf") for b, v in zip(buckets, r)}
        plan["order"] = [buckets[j] for j in np.argsort(-r, kind="stable")]
        plan["monotone"] = bool(all(r[j + 1] >= 0.95 * r[j] for j in range(len(r) - 1)))  # S1 的容許 5%
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nu", help="ν（nu_merged）檔；跟 --capacity 一起給時只用來設定 weighted 的速度比")
    ap.add_argument("--capacity", help="capacity.json，逗號分隔（每種卡一個）")
    ap.add_argument("--slo", help="--capacity 時用哪個 SLO（capacity.py 的 --slo 名稱）")
    ap.add_argument("--allow-censored", action="store_true")
    ap.add_argument("--n", required=True, help="例如 rtx5060=2,rtx4090=1")
    ap.add_argument("--sessions", help="--capacity 時：λ_i 改用多輪對話的長度分布（profiling/sharegpt_sessions.json）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    n = {k: int(v) for k, v in (s.split("=") for s in args.n.split(","))}
    if not (args.nu or args.capacity):
        ap.error("要給 --nu 或 --capacity")
    if args.capacity:
        if not args.slo:
            ap.error("--capacity 需要 --slo")
        nu_w = build(read_nu(args.nu), n)["type_weight"] if args.nu else None
        sess = json.loads(Path(args.sessions).read_text())["sessions"] if args.sessions else None
        plan = build_from_capacity(args.capacity.split(","), args.slo, n, args.allow_censored, nu_w, sess)
    else:
        plan = build(read_nu(args.nu), n)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({k: plan[k] for k in ("type_weight", "x", "bounds", "ratio", "order", "monotone") if k in plan}, indent=1))


if __name__ == "__main__":
    main()
