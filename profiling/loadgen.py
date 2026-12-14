#!/usr/bin/env python3
"""開迴路負載產生器：依排定的時間送出請求，不等前一筆回來（open-loop）。

用來量 SLO 容量 μ（docs/model.md 第 5.4 節）與做路由器比較（Q2）。closed-loop 掃描用 sweep.py。

到達來源（二選一）：
  --trace FILE.csv     Azure LLM inference trace 格式（TIMESTAMP, ContextTokens, GeneratedTokens），
                       依時間戳重播；--speed 2 表示時間壓縮成一半（到達率加倍）
  --rate R --classes IN:OUT[:WEIGHT],...
                       Poisson 到達，平均 R req/s，每筆依權重抽一個類別
--duration 秒：只送前 duration 秒內排定的請求。
--start-at Unix 時間：暖機後等到這個時刻才開始（t0）。好幾個 loadgen 要同時開始時用（例如 HAMi P6 的 K 片各一個，
  pod 啟動、pip install 的時間不一樣，2026-12-14 相差到 46 秒）；給一個大家都來得及的時刻，例如現在 + 120 秒。
  已經過了就立刻開始；實際晚了幾秒記在 meta 的 start_late_s。
in+out 超過 --max-model-len 的請求會把輸入截短到放得下（保留到達時間），截短的筆數記在 meta。

輸出（以 --out results/run.csv 為例）：
  results/run.csv          每筆請求一列（排定時間 sched_s、實際送出的延遲 lag_s、TTFT、TPOT……）
  results/run_metrics.csv  /metrics 時間序列（KV 使用率、running、waiting、preemption 累計）
  results/run_meta.json    指令、時間、vLLM 版本、cache 設定、trace 的 sha256、截短筆數

用法：
  python profiling/loadgen.py --url http://localhost:18000 --gpu rtx5060 \
      --trace data/AzureLLMInferenceTrace_conv.csv --speed 0.5 --duration 600 --out results/conv_5060.csv
  python profiling/loadgen.py --url http://localhost:18000 --gpu rtx5060 \
      --rate 2 --classes 128:64,3072:256 --duration 300 --out results/poisson_5060.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent))
from sweep import (METRICS, cache_config, get_json, get_metrics_text, make_connector, one_request,  # noqa: E402
                   sample_metrics, utc_now)

FIELDS = ["gpu", "model", "req_idx", "sched_s", "lag_s", "in_len", "out_len", "in_len_orig",
          "ok", "ttft_s", "tpot_s", "e2e_s", "out_tokens", "start_ts", "error"]


def load_trace(path: str, speed: float, duration: float) -> list[tuple[float, int, int]]:
    """回傳 [(排定時間（秒，從 0 起算）, in, out)]。時間戳取到微秒（檔案裡是 7 位小數）。"""
    rows = list(csv.DictReader(open(path)))
    ts = [datetime.fromisoformat(r["TIMESTAMP"][:26]).timestamp() for r in rows]
    t0 = min(ts)
    out = [((t - t0) / speed, int(r["ContextTokens"]), int(r["GeneratedTokens"])) for t, r in zip(ts, rows)]
    return sorted(a for a in out if a[0] < duration)


def poisson(rate: float, classes: list[tuple[int, int, float]], duration: float,
            rng: random.Random) -> list[tuple[float, int, int]]:
    out, t = [], rng.expovariate(rate)
    weights = [w for _, _, w in classes]
    while t < duration:
        i, o, _ = rng.choices(classes, weights)[0]
        out.append((t, i, o))
        t += rng.expovariate(rate)
    return out


def parse_classes(s: str) -> list[tuple[int, int, float]]:
    out = []
    for part in s.split(","):
        f = part.split(":")
        out.append((int(f[0]), int(f[1]), float(f[2]) if len(f) > 2 else 1.0))
    return out


async def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--gpu", required=True, help="標記用，例如 rtx5060 / rtx4090 / fleet-rr")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", help="Azure LLM inference trace CSV")
    src.add_argument("--rate", type=float, help="Poisson 平均到達率（req/s），要搭配 --classes")
    ap.add_argument("--classes", type=parse_classes, help="IN:OUT[:WEIGHT],...")
    ap.add_argument("--speed", type=float, default=1.0, help="trace 時間壓縮倍數")
    ap.add_argument("--duration", type=float, required=True, help="只送前幾秒的請求")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--metrics-interval", type=float, default=1.0)
    ap.add_argument("--vocab-hi", type=int, default=30000)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-at", type=float, help="Unix 時間（秒）：暖機後等到這時刻才開始，讓好幾個 loadgen 同時開始")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.rate is not None and not args.classes:
        ap.error("--rate 需要 --classes")
    random.seed(args.seed)  # 隨機 prompt（sweep.one_request 用全域 random）
    rng = random.Random(args.seed)

    if args.trace:
        arrivals = load_trace(args.trace, args.speed, args.duration)
        source = dict(trace=args.trace, trace_sha256=hashlib.sha256(Path(args.trace).read_bytes()).hexdigest())
    else:
        arrivals = poisson(args.rate, args.classes, args.duration, rng)
        source = dict(rate=args.rate, classes=args.classes)
    plan = []  # (排定時間, 截短後的 in, out, 原始 in)
    for t, i, o in arrivals:
        o = min(o, args.max_model_len - 1)
        plan.append((t, max(1, min(i, args.max_model_len - o)), o, i))  # 輸入至少 1 token
    n_clipped = sum(1 for _, i, _, i0 in plan if i != i0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = out.with_name(out.stem + "_metrics.csv")
    meta_path = out.with_name(out.stem + "_meta.json")
    async with aiohttp.ClientSession(connector=make_connector()) as session:
        model = (await get_json(session, f"{args.url}/v1/models"))["data"][0]["id"]
        meta = dict(date_utc_start=utc_now(), argv=sys.argv if argv is None else ["loadgen.py", *argv],
                    args={k: v for k, v in vars(args).items() if k != "classes"}, **source, model=model,
                    server_version=(await get_json(session, f"{args.url}/version")).get("version"),
                    cache_config_info=cache_config(await get_metrics_text(session, args.url)),
                    n_requests=len(plan), n_clipped_to_max_model_len=n_clipped,
                    python=platform.python_version(), client_platform=platform.platform())
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"model={model} requests={len(plan)} clipped={n_clipped} "
              f"mean_rate={len(plan) / args.duration:.2f}/s vllm={meta['server_version']}", flush=True)
        await one_request(session, args.url, model, 32, 8, args.vocab_hi, args.timeout)  # 暖機
        if args.start_at is not None:
            wait = args.start_at - time.time()
            if wait > 0:
                print(f"等到 --start-at（{wait:.1f} 秒後）才開始", flush=True)
                await asyncio.sleep(wait)

        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            stop = asyncio.Event()
            sampler = asyncio.create_task(sample_metrics(session, args.url, args.metrics_interval, stop))
            t0 = time.perf_counter()
            meta["t0_epoch"] = time.time()  # sched_s 的 0 點（analysis/estimate.py 用）
            if args.start_at is not None:
                meta["start_at"] = args.start_at
                meta["start_late_s"] = meta["t0_epoch"] - args.start_at
                if meta["start_late_s"] > 1:
                    print(f"注意：比 --start-at 晚了 {meta['start_late_s']:.1f} 秒才開始", flush=True)

            async def fire(k, t, in_len, out_len, in_orig):
                await asyncio.sleep(max(0.0, t0 + t - time.perf_counter()))
                lag = time.perf_counter() - (t0 + t)
                res = await one_request(session, args.url, model, in_len, out_len, args.vocab_hi, args.timeout)
                writer.writerow(dict(gpu=args.gpu, model=model, req_idx=k, sched_s=round(t, 6),
                                     lag_s=round(lag, 6), in_len=in_len, out_len=out_len,
                                     in_len_orig=in_orig, **res))

            await asyncio.gather(*(fire(k, *a) for k, a in enumerate(plan)))
            stop.set()
            samples = await sampler
        with open(metrics_path, "w", newline="") as mf:
            mw = csv.DictWriter(mf, fieldnames=["t", *METRICS], restval="")
            mw.writeheader()
            mw.writerows(samples)
        meta["date_utc_end"] = utc_now()
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"done → {out}, {metrics_path.name}, {meta_path.name}")


if __name__ == "__main__":
    asyncio.run(main())
