#!/usr/bin/env python3
"""整理 scripts/fleet_compare.sh 的結果：每個 (策略, 速率) 一列。

SLO 用 docs/slo_proposal.md 的提案 A（**團隊還沒決定，暫用**）：
  TTFT ≤ max(1 s, L / 1536)、TPOT ≤ 100 ms，同時滿足才算達標；失敗、取消的請求算不達標；α = 0.9，每個輸入長度分開算。
欄位：
  n / ok        送出的請求數 / 成功數
  att_all       全部請求的達標比例
  att_min       五個輸入長度中最差的達標比例（goodput 判定用這個 ≥ α）
  ttft_p50/p99、tpot_p50/p99（秒；只算成功的）
  frac_4090     送到 4090 的比例
  lag_p99       負載產生器的送出延遲（太大代表負載產生器自己跟不上，那一列不可信）
最後印出每個策略的 goodput 速率 = 每個輸入長度都 ≥ α 的最大速率（只在量過的速率中找；以下都不合格時記 <最小速率）。

用法：python3 analysis/fleet_report.py results/fleet/<run> [--alpha 0.9] [--tpot 0.1]
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--tpot", type=float, default=0.1)
    ap.add_argument("--ttft-min", type=float, default=1.0)
    ap.add_argument("--ttft-tps", type=float, default=1536)
    args = ap.parse_args(argv)

    def good(r):
        if r["ok"] != "1":
            return False
        lim = max(args.ttft_min, int(r["in_len"]) / args.ttft_tps)
        return float(r["ttft_s"]) <= lim and float(r["tpot_s"]) <= args.tpot

    rows = []
    for f in sorted(Path(args.run).glob("r*_*.csv")):
        m = re.fullmatch(r"r([\d.]+)_([a-z0-9]+)\.csv", f.name)
        if not m:
            continue
        rs = list(csv.DictReader(open(f)))
        if not rs:
            continue
        ok = [r for r in rs if r["ok"] == "1"]
        by_in = defaultdict(list)
        for r in rs:
            by_in[int(r["in_len"])].append(good(r))
        att = {i: sum(v) / len(v) for i, v in sorted(by_in.items())}
        rows.append(dict(
            policy=m[2], rate=float(m[1]), n=len(rs), ok=len(ok),
            att_all=sum(good(r) for r in rs) / len(rs), att_min=min(att.values()),
            **{f"att_{i}": v for i, v in att.items()},
            ttft_p50=pct([float(r["ttft_s"]) for r in ok], 0.5), ttft_p99=pct([float(r["ttft_s"]) for r in ok], 0.99),
            tpot_p50=pct([float(r["tpot_s"]) for r in ok], 0.5), tpot_p99=pct([float(r["tpot_s"]) for r in ok], 0.99),
            frac_4090=sum(r["gpu_type"] == "rtx4090" for r in rs) / len(rs),
            lag_p99=pct([float(r["lag_s"]) for r in rs if r["lag_s"]], 0.99),
        ))
    rows.sort(key=lambda r: (r["policy"], r["rate"]))
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = Path(args.run) / "summary.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    print(f"SLO（暫用提案 A）：TTFT ≤ max({args.ttft_min}s, L/{args.ttft_tps:g})、TPOT ≤ {args.tpot * 1000:g} ms、α = {args.alpha}")
    print(f"{'policy':9s} {'rate':>5s} {'n':>5s} {'ok%':>6s} {'att_all':>7s} {'att_min':>7s} "
          f"{'TTFT50':>7s} {'TTFT99':>7s} {'TPOT50':>7s} {'TPOT99':>7s} {'→4090':>6s} {'lag99':>6s}")
    for r in rows:
        print(f"{r['policy']:9s} {r['rate']:5g} {r['n']:5d} {100 * r['ok'] / r['n']:6.1f} {r['att_all']:7.3f} "
              f"{r['att_min']:7.3f} {r['ttft_p50']:7.3f} {r['ttft_p99']:7.2f} {r['tpot_p50'] * 1000:6.1f}m "
              f"{r['tpot_p99'] * 1000:6.1f}m {r['frac_4090']:6.2f} {r['lag_p99']:6.3f}")
    print("\ngoodput 速率（每個輸入長度都達標 ≥ α 的最大速率）：")
    for pol in sorted({r["policy"] for r in rows}):
        rs = [r for r in rows if r["policy"] == pol]
        okr = [r["rate"] for r in rs if r["att_min"] >= args.alpha]
        print(f"  {pol:9s} {max(okr) if okr else '<' + format(min(r['rate'] for r in rs), 'g')}")
    print(f"寫入 {out}")


if __name__ == "__main__":
    main()
