#!/usr/bin/env python3
"""HackMD 12/06 第 1.1 節：一張卡、每個長度分桶，在 SLO 下能撐的最大到達率 C_{g,i}（req/s）。

作法（判準在 analysis/estimate.py 的 D18–D20，跑之前寫定）：
  - 每個分桶的負載 = 代表值輸入 + 該分桶在 Azure trace 裡的輸出組成（D20），Poisson 到達（profiling/loadgen.py）。
  - 每個速率跑 --duration 秒；丟掉前 30 秒（暖機），看 TTFT、TPOT 的 p95 是否在門檻內、積壓是否穩定（D18）。
  - 所有 SLO 共用同一批量測；每個 SLO 依 D19 往上找到不合格、再用幾何中點補到 5% 以內。
  - 結果無效（D12：client 跟不上、非逾時的失敗）時換種子重跑一次，還是無效就停。
  - 只因積壓「不穩定」而不合格時再跑一次確認（D18(b)）；速率不低於 20 / (duration − warmup)（D19）。
  - 可以中斷再接著跑：同一個 --out 目錄裡已經跑完的速率直接讀回來（沒跑完的重跑）。

用法（叢集上：負載 pod 跟 vLLM 同節點，跟 sweep 一樣）：
  python profiling/capacity.py --url http://localhost:18000 --gpu rtx5060 \
      --trace data/AzureLLMInferenceTrace_conv.csv --start 256=4,768=2,1536=1,3072=0.5 \
      --slo strict=0.5,0.05 --slo relaxed=1.5,0.1 --duration 300 --out results/capacity/<時間>-rtx5060
輸出：<out>/b<分桶>_r<速率>.csv（loadgen 的每筆請求、_metrics、_meta）與 <out>/capacity.json（每個速率的 p95、
信賴區間、是否合格，以及每個 SLO 的 C）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))
import loadgen  # noqa: E402
from estimate import (bucket_classes, capacity_from, load_meta, load_rows, next_rate, slo_p95,  # noqa: E402
                      validity)
from sweep import utc_now  # noqa: E402


def parse_slo(s: str) -> tuple[str, float, float]:
    name, v = s.split("=")
    ttft, tpot = (float(x) for x in v.split(","))
    return name, ttft, tpot


def parse_start(s: str, buckets) -> dict[int, float]:
    if "=" not in s:
        return {b: float(s) for b in buckets}
    return {int(k): float(v) for k, v in (kv.split("=") for kv in s.split(","))}


def run_path(out: Path, b: int, rate: float, tag: str = "") -> Path:
    return out / f"b{b}_r{rate:.4f}{tag}.csv"


def complete(path: Path) -> bool:
    """接著跑時只信任跑完的量測：meta 有結束時間、每筆排定的請求都有一列（中斷的會少了最慢的那些）。"""
    if not path.exists():
        return False
    try:
        meta = load_meta(path)
        return "date_utc_end" in meta and len(load_rows(path)) == meta["n_requests"]
    except (OSError, ValueError, KeyError):
        return False


async def run_once(args, b, classes, rate, tag, seed) -> tuple[Path, list, dict]:
    path = run_path(args.out, b, rate, tag)
    if not complete(path):
        spec = ",".join(f"{i}:{o}:{w}" for i, o, w in classes)
        await loadgen.main(["--url", args.url, "--gpu", args.gpu, "--rate", f"{rate:.6f}", "--classes", spec,
                            "--duration", str(args.duration), "--seed", str(seed),
                            "--max-model-len", str(args.max_model_len), "--timeout", str(args.timeout),
                            "--out", str(path)])
    return path, load_rows(path), load_meta(path)


async def measure(args, b, classes, rate) -> dict:
    """量一個速率：無效（D12）時換種子重跑一次；只因「不穩定」而不合格時再跑一次確認（D18(b)）。"""
    for attempt, tag in ((0, ""), (1, "_retry")):
        path, rows, meta = await run_once(args, b, classes, rate, tag, args.seed + 1000 * attempt)
        ok, why = validity(rows)
        if ok:
            break
        print(f"  b{b} r={rate:.4f} 無效（D12）：{why}" + ("，換種子重跑" if attempt == 0 else ""), flush=True)
    else:
        return dict(rate=rate, file=path.name, valid=False, why=why)
    res = {name: slo_p95(rows, t1, t2, meta["t0_epoch"], args.duration, rate, args.warmup)
           for name, t1, t2 in args.slo}
    if any(r["p95_ttft"] <= t1 and r["p95_tpot"] <= t2 and not r["stable"]
           for (name, t1, t2), r in zip(args.slo, res.values())):
        print(f"  b{b} r={rate:.4f} 只有積壓判成不穩定，換種子再跑一次確認", flush=True)
        _, rows2, meta2 = await run_once(args, b, classes, rate, "_confirm", args.seed + 2000)
        for name, t1, t2 in args.slo:
            r2 = slo_p95(rows2, t1, t2, meta2["t0_epoch"], args.duration, rate, args.warmup)
            r = res[name]
            r["confirm_stable"] = r2["stable"]
            r["stable"] = r["stable"] or r2["stable"]  # 兩次都不穩定才算不穩定
            r["passed"] = bool(r["p95_ttft"] <= t1 and r["p95_tpot"] <= t2 and r["stable"])
    return dict(rate=rate, file=path.name, valid=True, slo=res)


async def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--bucket", type=int, action="append", help="只量這些分桶（預設全部 4 個）")
    ap.add_argument("--start", default="1.0", help="起始速率：一個數，或 256=4,768=2,...")
    ap.add_argument("--slo", type=parse_slo, action="append", required=True, help="名稱=TTFT秒,TPOT秒（p95），可重複")
    ap.add_argument("--duration", type=float, default=300)
    ap.add_argument("--warmup", type=float, default=30, help="D18 的暖機秒數（只有測試才改）")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    mix = bucket_classes(args.trace)
    buckets = args.bucket or sorted(mix)
    start = parse_start(args.start, buckets)
    summary_path = args.out / "capacity.json"
    summary = dict(gpu=args.gpu, date_utc_start=utc_now(), argv=sys.argv if argv is None else ["capacity.py", *argv],
                   slo={n: dict(p95_ttft_s=t1, p95_tpot_s=t2) for n, t1, t2 in args.slo},
                   duration_s=args.duration, warmup_s=args.warmup, python=platform.python_version(), buckets={})

    for b in buckets:
        classes = mix[b]
        runs: dict[float, dict] = {}
        print(f"[{args.gpu}] 分桶 {b}：類別 {classes}", flush=True)
        floor = 20.0 / (args.duration - args.warmup)  # D19：穩態區間平均至少 20 筆
        for name, _, _ in args.slo:  # 依序（嚴的先）找每個 SLO 的 C，量過的速率共用
            n_new = 0
            while True:
                passed = {r: x["slo"][name]["passed"] for r, x in runs.items() if x["valid"]}
                rate = start[b] if not passed else next_rate(passed, floor)
                if n_new >= 12:  # 每個 SLO 最多再量 12 個速率
                    rate = None
                if rate is None:
                    break
                rate = round(rate, 4)
                if rate in runs:  # 四捨五入後撞到量過的速率：已經收斂到格點精度
                    break
                runs[rate] = x = await measure(args, b, classes, rate)
                n_new += 1
                if not x["valid"]:
                    raise SystemExit(f"b{b} r={rate} 兩次都無效，先查原因（{x['why']}）")
                s = x["slo"][name]
                print(f"  b{b} r={rate:.4f} [{name}] p95 TTFT={s['p95_ttft']:.3f}s TPOT={s['p95_tpot']:.4f}s "
                      f"stable={s['stable']} → {'合格' if s['passed'] else '不合格'}", flush=True)
        caps = {name: capacity_from({r: x["slo"][name]["passed"] for r, x in runs.items() if x["valid"]}, floor)
                for name, _, _ in args.slo}
        summary["buckets"][str(b)] = dict(classes=classes, capacity=caps,
                                         runs=[runs[r] for r in sorted(runs)])
        summary["date_utc_end"] = utc_now()
        summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
        print(f"  b{b}：" + "，".join(f"{n} C={c['C']}" + ("" if c["converged"] else "（未收斂）")
                                     for n, c in caps.items()), flush=True)
    print(f"done → {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
