#!/usr/bin/env python3
"""整理 scripts/fleet_compare.sh 的結果：每個 (策略, 速率) 一列。

預設 SLO 是 docs/slo_proposal.md 的提案 A（歷史，只有 12/03 那次用過）：
  TTFT ≤ max(1 s, L / 1536)、TPOT ≤ 100 ms，同時滿足才算達標；失敗、取消的請求算不達標；α = 0.9，每個輸入長度分開算。
之後的報告都用 --hackmd（HackMD 每個桶的 p95：Strict 0.5,0.05、Relaxed 1.5,0.1）。
欄位：
  n / ok        送出的請求數 / 成功數
  att_all       全部請求的達標比例
  att_min       五個輸入長度中最差的達標比例（goodput 判定用這個 ≥ α）
  ttft_p50/p99、tpot_p50/p99（秒；只算成功的）
  frac_4090     送到 4090 的比例
  lag_p99       負載產生器的送出延遲（太大代表負載產生器自己跟不上，那一列不可信）
最後印出每個策略的 goodput 速率 = 每個輸入長度都 ≥ α 的最大速率（只在量過的速率中找；以下都不合格時記 <最小速率）。

--hackmd TTFT,TPOT（秒）改用 HackMD 12/06 的 SLO：每筆請求 TTFT ≤ TTFT 且 TPOT ≤ TPOT 才算達標；
每個分桶的判定用 analysis/estimate.py 的 D18（slo_p95：去掉前 30 秒、失敗與退回的請求算 1e9 秒、積壓不能一直變大）。
goodput 速率照 D2：由低往高，第一個「有任何種子不合格（或缺檔）」的速率的前一格；退回的請求算不合格，
所以 lp_admit 系列在超載時一定不合格，它們要看 goodput_rps 與 token_goodput（docs/model.md 10.3 Q5，描述性）。
送出前就被取消、沒寫進結果的請求（meta 的 n_unsent > 0）會讓那一列無效。
另外加三欄（HackMD 的核心評估）：
  goodput_rps   達標請求數 / 送請求的時間（req/s）
  token_goodput 達標請求的 (輸入 + 輸出) token 數 / 送請求的時間（tokens/s）
  reject        lp_admit 退回的比例

用法：python3 analysis/fleet_report.py results/fleet/<run> [--alpha 0.9] [--tpot 0.1]
      python3 analysis/fleet_report.py results/fleet/<run> --hackmd 0.5,0.05
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import estimate as E  # noqa: E402
sys.path.insert(0, str(Path(__file__).parents[1] / "serving"))
from policy import bucket_of  # noqa: E402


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
    ap.add_argument("--hackmd", help="TTFT,TPOT（秒）：HackMD 12/06 的 p95 SLO")
    args = ap.parse_args(argv)
    hm = tuple(float(v) for v in args.hackmd.split(",")) if args.hackmd else None

    def good(r):
        if r["ok"] != "1":
            return False
        if hm:
            return float(r["ttft_s"]) <= hm[0] and float(r["tpot_s"]) <= hm[1]
        lim = max(args.ttft_min, int(r["in_len"]) / args.ttft_tps)
        return float(r["ttft_s"]) <= lim and float(r["tpot_s"]) <= args.tpot

    rows = []
    for f in sorted(Path(args.run).glob("r*_*.csv")):
        m = re.fullmatch(r"r([\d.]+)_([a-z0-9_]+?)(?:_s(\d+))?\.csv", f.name)
        if not m or f.stem.endswith("_metrics"):
            continue
        rs = list(csv.DictReader(open(f)))
        if not rs:
            continue
        ok = [r for r in rs if r["ok"] == "1"]
        meta = json.loads(f.with_name(f.stem + "_meta.json").read_text())
        # 分桶（HackMD B1–B4）：Poisson 負載的 in_len 就是格點；多輪對話（--sessions）的對到所屬分桶
        grid = sorted({int(i) for g in meta["plan"]["x"] for i in meta["plan"]["x"][g]})
        bk = lambda n: bucket_of(int(n), grid, meta["plan"].get("bucket_upper"))  # noqa: E731
        by_in = defaultdict(list)
        for r in rs:
            by_in[bk(r["in_len"])].append(good(r))
        att = {i: sum(v) / len(v) for i, v in sorted(by_in.items())}
        dur = float(meta["duration"])
        extra = {}
        if hm:  # HackMD：每個分桶照 D18 判定
            typed = E.load_rows(f)
            for i in sorted(by_in):
                s = E.slo_p95([r for r in typed if bk(r["in_len"]) == i], hm[0], hm[1], meta["t0_epoch"], dur,
                              float(m[1]))
                extra[f"p95ttft_{i}"], extra[f"p95tpot_{i}"] = s["p95_ttft"], s["p95_tpot"]
                extra[f"stable_{i}"], extra[f"pass_{i}"] = int(s["stable"]), int(s["passed"])
            extra["slo_pass"] = int(all(v for k, v in extra.items() if k.startswith("pass_")))
        extra["n_unsent"] = int(meta.get("n_unsent") or 0)
        if extra["n_unsent"] and hm:
            extra["slo_pass"] = 0
        # 2.3（docs/research_log.md 2026-12-10 的 P23-1/2）：前綴在慢卡、主卡型是快卡的那些輪次
        b_turns = [r for r in rs if "sticky" in r.get("route", "") or "migrate" in r.get("route", "")]
        if b_turns:  # 比例用全部（含失敗的），TTFT 只用成功的
            extra["n_B"] = len(b_turns)
            extra["sticky_share"] = round(sum("sticky" in r["route"] for r in b_turns) / len(b_turns), 4)
            extra["ttft_p50_B"] = pct([float(r["ttft_s"]) for r in b_turns if r["ok"] == "1"], 0.5)
        mf = f.with_name(f.stem + "_metrics.csv")  # P23-3：vLLM 前綴快取命中率 = Σ 各台 hits 增量 / Σ queries 增量
        if mf.exists():
            t0 = float(meta.get("t0_epoch", 0))  # 多輪對話暖身段（t0 之前）不算
            ms = [x for x in csv.DictReader(open(mf)) if float(x["t"]) >= t0]
            if ms and ms[0].get("vllm:prefix_cache_queries_total") is not None:
                d = defaultdict(lambda: [None, None])
                for x in ms:
                    if x["vllm:prefix_cache_queries_total"]:
                        e = d[x["backend"]]
                        v = (float(x["vllm:prefix_cache_hits_total"] or 0), float(x["vllm:prefix_cache_queries_total"]))
                        e[0], e[1] = e[0] or v, v
                q = sum(e[1][1] - e[0][1] for e in d.values())
                if q > 0:
                    extra["prefix_hit"] = round(sum(e[1][0] - e[0][0] for e in d.values()) / q, 4)
        goods = [r for r in rs if good(r)]
        rows.append(dict(
            policy=m[2], seed=int(m[3]) if m[3] else 0, rate=float(m[1]), n=len(rs), ok=len(ok),
            rate_real=round(len(rs) / dur, 3),  # 實際送出的速率（多輪對話是閉迴路，會低於名目的 rate）
            att_all=len(goods) / len(rs), att_min=min(att.values()),
            **{f"att_{i}": v for i, v in att.items()},
            goodput_rps=len(goods) / dur,
            token_goodput=sum(int(r["in_len"]) + int(r["out_len"]) for r in goods) / dur,
            reject=sum(r["error"] == "rejected" for r in rs) / len(rs),
            **extra,
            ttft_p50=pct([float(r["ttft_s"]) for r in ok], 0.5), ttft_p99=pct([float(r["ttft_s"]) for r in ok], 0.99),
            tpot_p50=pct([float(r["tpot_s"]) for r in ok], 0.5), tpot_p99=pct([float(r["tpot_s"]) for r in ok], 0.99),
            ttft_p95=pct([float(r["ttft_s"]) for r in ok], 0.95), tpot_p95=pct([float(r["tpot_s"]) for r in ok], 0.95),
            frac_4090=sum(r["gpu_type"] == "rtx4090" for r in rs) / len(rs),
            lag_p99=pct([float(r["lag_s"]) for r in rs if r["lag_s"]], 0.99),
        ))
    rows.sort(key=lambda r: (r["policy"], r["rate"], r["seed"]))
    cols = list(dict.fromkeys(k for r in rows for k in r))
    out = Path(args.run) / "summary.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    if hm:
        print(f"SLO（HackMD 12/06）：每個分桶 TTFT p95 ≤ {hm[0]:g}s、TPOT p95 ≤ {hm[1] * 1000:g} ms")
    else:
        print(f"SLO（暫用提案 A）：TTFT ≤ max({args.ttft_min}s, L/{args.ttft_tps:g})、TPOT ≤ {args.tpot * 1000:g} ms、α = {args.alpha}")
    print(f"{'policy':9s} {'rate':>5s} {'n':>5s} {'ok%':>6s} {'att_all':>7s} {'att_min':>7s} "
          f"{'TTFT50':>7s} {'TTFT99':>7s} {'TPOT50':>7s} {'TPOT99':>7s} {'→4090':>6s} {'lag99':>6s} {'good/s':>7s} {'tok/s':>8s} {'rej':>5s}")
    for r in rows:
        label = r["policy"] + (f"/s{r['seed']}" if r["seed"] else "")
        print(f"{label:9s} {r['rate']:5g} {r['n']:5d} {100 * r['ok'] / r['n']:6.1f} {r['att_all']:7.3f} "
              f"{r['att_min']:7.3f} {r['ttft_p50']:7.3f} {r['ttft_p99']:7.2f} {r['tpot_p50'] * 1000:6.1f}m "
              f"{r['tpot_p99'] * 1000:6.1f}m {r['frac_4090']:6.2f} {r['lag_p99']:6.3f} {r['goodput_rps']:7.2f} "
              f"{r['token_goodput']:8.0f} {r['reject']:5.2f}" + (f"  {'PASS' if r['slo_pass'] else 'fail'}" if hm else "")
              + ("  ← lag_p99 > 0.1 s：負載產生器跟不上，這列不可信（D12）" if r["lag_p99"] > 0.1 else ""))
    print("\ngoodput 速率（" + ("每個分桶 p95 都合格" if hm else "每個輸入長度都達標 ≥ α") + "的最大速率）：")
    for pol in sorted({r["policy"] for r in rows}):
        rs = [r for r in rows if r["policy"] == pol]
        passed = defaultdict(list)  # 同一個速率的所有種子都合格才算；缺種子算不合格（docs/model.md 10.3）
        for r in rs:
            passed[r["rate"]].append(r["slo_pass"] if hm else r["att_min"] >= args.alpha)
        n_seeds = max(len(v) for v in passed.values())
        best = None
        for rate in sorted(passed):  # D2：第一個不合格的前一格
            if len(passed[rate]) < n_seeds or not all(passed[rate]):
                break
            best = rate
        print(f"  {pol:13s} {best if best is not None else '<' + format(min(passed), 'g')}"
              + (f"（{n_seeds} 個種子）" if n_seeds > 1 else ""))
    print(f"寫入 {out}")


if __name__ == "__main__":
    main()
