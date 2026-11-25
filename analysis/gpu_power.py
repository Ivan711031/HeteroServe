#!/usr/bin/env python3
"""每個 sweep 點的 GPU 功耗（HackMD 目標 B：以實測瓦數當成本）。

從 Prometheus（正式機 docker 上的 localhost:9090，job nvidia-gpu-exporter，每 2 秒抓一次）讀
nvidia_smi_power_draw_watts 與 nvidia_smi_utilization_gpu_ratio，依 sweep.py 每筆請求的時間，
算出每個點在執行期間的平均功耗與每個請求、每個輸出 token 的能耗。只做唯讀查詢，只用標準函式庫。

GPU 要用 UUID 指定：exporter 是用 NodePort 抓的，instance 標籤是「被連到的節點」，不是 GPU 所在的節點。
UUID 從被測 pod 裡讀（kubectl exec <pod> -- nvidia-smi --query-gpu=uuid --format=csv,noheader），
Prometheus 的 uuid 標籤沒有 "GPU-" 前綴，這裡會自動去掉。UUID 不寫進輸出檔。

每個點的時間窗：該點第一個請求送出 → 最後一個請求結束（start_ts + e2e_s；失敗的請求用 start_ts）。
  power_mean_w     時間窗內的平均功耗（含閒置功耗，即整張卡的實際耗電）
  energy_per_req_j power_mean_w × 時間窗長度 / 成功的請求數
  out_tok_per_j    成功請求的輸出 token 總數 / (power_mean_w × 時間窗長度)
  idle_w           第一個點開始前 120 秒內的功耗中位數（vLLM 已載入模型、沒有請求），另存在 meta

用法（在正式機上）：
  python3 analysis/gpu_power.py --csv results/profiling/<run>/profile_rtx5060.csv --uuid GPU-xxxx \
      [--prom http://localhost:9090] [--out <run>/power_rtx5060.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

STEP_S = 2  # 跟 Prometheus 的 scrape_interval 一樣


def query_range(prom: str, query: str, start: float, end: float) -> list[tuple[float, float]]:
    qs = urllib.parse.urlencode(dict(query=query, start=f"{start:.3f}", end=f"{end:.3f}", step=STEP_S))
    with urllib.request.urlopen(f"{prom}/api/v1/query_range?{qs}", timeout=60) as r:
        res = json.load(r)["data"]["result"]
    if len(res) > 1:
        raise SystemExit(f"{query} 有 {len(res)} 條序列，UUID 應該只對到一張卡")
    return [(float(t), float(v)) for t, v in res[0]["values"]] if res else []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="sweep.py 的每筆請求 CSV")
    ap.add_argument("--uuid", required=True, help="GPU UUID（可含 GPU- 前綴）")
    ap.add_argument("--prom", default="http://localhost:9090")
    ap.add_argument("--out", help="預設：<csv 同目錄>/power_<gpu>.csv")
    args = ap.parse_args(argv)
    uuid = args.uuid.removeprefix("GPU-")

    pts: dict[tuple, list[dict]] = defaultdict(list)
    for r in csv.DictReader(open(args.csv)):
        pts[(int(r["in_len"]), int(r["out_len"]), int(r["concurrency"]))].append(r)
    gpu = next(iter(pts.values()))[0]["gpu"]
    out = Path(args.out) if args.out else Path(args.csv).with_name(f"power_{gpu}.csv")

    def sel(metric):
        return f'{metric}{{uuid="{uuid}"}}'

    first = min(float(r["start_ts"]) for rs in pts.values() for r in rs)
    idle = [v for _, v in query_range(args.prom, sel("nvidia_smi_power_draw_watts"), first - 120, first - 2)]
    if not idle:
        raise SystemExit("查不到功耗資料：UUID 對嗎？Prometheus 還保留那段時間嗎？")
    idle_w = statistics.median(idle)

    rows = []
    for (i, o, c), rs in pts.items():  # 依 CSV 中的順序（= 執行順序）
        t0 = min(float(r["start_ts"]) for r in rs)
        t1 = max(float(r["start_ts"]) + (float(r["e2e_s"]) if r["ok"] == "1" else 0.0) for r in rs)
        pw = [v for _, v in query_range(args.prom, sel("nvidia_smi_power_draw_watts"), t0, t1)]
        ut = [v for _, v in query_range(args.prom, sel("nvidia_smi_utilization_gpu_ratio"), t0, t1)]
        ok = [r for r in rs if r["ok"] == "1"]
        dur = t1 - t0
        p = statistics.fmean(pw) if pw else float("nan")
        energy = p * dur
        toks = sum(int(r["out_tokens"]) for r in ok)
        rows.append(dict(
            gpu=gpu, in_len=i, out_len=o, concurrency=c, window_s=round(dur, 2), samples=len(pw),
            power_mean_w=round(p, 1), power_max_w=round(max(pw), 1) if pw else "",
            util_mean=round(statistics.fmean(ut), 3) if ut else "",
            n_ok=len(ok), energy_per_req_j=round(energy / len(ok), 2) if ok else "",
            out_tok_per_j=round(toks / energy, 3) if energy > 0 else "",
        ))
        print(f"in={i:5d} out={o:5d} c={c:4d} | {dur:7.1f}s n={len(pw):4d} | "
              f"P={p:6.1f} W | util={rows[-1]['util_mean']} | {rows[-1]['energy_per_req_j']} J/req | "
              f"{rows[-1]['out_tok_per_j']} tok/J", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = dict(source_csv=Path(args.csv).name, gpu=gpu, idle_w_median=round(idle_w, 1), idle_samples=len(idle),
                step_s=STEP_S, metric="nvidia_smi_power_draw_watts")
    out.with_name(out.stem + "_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"閒置功耗（第一個點前 120 秒的中位數）：{idle_w:.1f} W；寫入 {out}")


if __name__ == "__main__":
    main()
