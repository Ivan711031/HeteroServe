#!/usr/bin/env python3
"""第 2 步：單卡 profiling 掃描。

對一個 vLLM OpenAI 相容端點，掃描 (輸入長度, 輸出長度, 並發數) 的組合，
量測每筆請求的 TTFT、TPOT、E2E latency，輸出成 CSV。

- 輸入長度用隨機 token id 精確控制（vLLM 的 /v1/completions 接受 token id list）。
- 輸出長度用 max_tokens + ignore_eos 固定。
- 每個組合在指定並發下，持續送出 --requests-per-point 筆請求（closed-loop）。

用法：
  python profiling/sweep.py --url http://localhost:18000 --gpu rtx5060 \
      --in-lens 128,512,1024,2048,4096 --out-lens 64,256,1024 \
      --concurrency 1,4,16,64 --requests-per-point 32 \
      --out results/profile_rtx5060.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import time
from pathlib import Path

import aiohttp

FIELDS = [
    "gpu", "model", "in_len", "out_len", "concurrency", "req_idx",
    "ok", "ttft_s", "tpot_s", "e2e_s", "out_tokens", "start_ts", "error",
]


def parse_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


async def get_model(session: aiohttp.ClientSession, url: str) -> str:
    async with session.get(f"{url}/v1/models") as r:
        return (await r.json())["data"][0]["id"]


async def one_request(session, url, model, in_len, out_len, vocab_hi, timeout):
    prompt = [random.randint(1000, vocab_hi) for _ in range(in_len)]
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": out_len,
        "min_tokens": out_len,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    start_ts = time.time()
    token_times: list[float] = []
    out_tokens = None
    try:
        async with session.post(f"{url}/v1/completions", json=body,
                                timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            if r.status != 200:
                return dict(ok=0, error=f"HTTP {r.status}: {(await r.text())[:200]}", start_ts=start_ts)
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    out_tokens = chunk["usage"].get("completion_tokens")
                if chunk.get("choices") and chunk["choices"][0].get("text"):
                    token_times.append(time.perf_counter())
    except Exception as e:  # noqa: BLE001
        return dict(ok=0, error=repr(e)[:200], start_ts=start_ts)

    if not token_times:
        return dict(ok=0, error="no tokens", start_ts=start_ts)
    t_end = token_times[-1]
    n = out_tokens or len(token_times)
    ttft = token_times[0] - t0
    tpot = (t_end - token_times[0]) / (n - 1) if n > 1 else 0.0
    return dict(ok=1, ttft_s=ttft, tpot_s=tpot, e2e_s=t_end - t0,
                out_tokens=n, start_ts=start_ts, error="")


async def run_point(session, args, model, in_len, out_len, conc, writer):
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(args.requests_per_point):
        queue.put_nowait(i)
    rows = []

    async def worker():
        while True:
            try:
                idx = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            res = await one_request(session, args.url, model, in_len, out_len,
                                    args.vocab_hi, args.timeout)
            row = dict(gpu=args.gpu, model=model, in_len=in_len, out_len=out_len,
                       concurrency=conc, req_idx=idx, **res)
            writer.writerow(row)
            rows.append(row)

    await asyncio.gather(*(worker() for _ in range(conc)))
    good = [r for r in rows if r["ok"]]
    if good:
        p = lambda xs, q: statistics.quantiles(xs, n=100)[q - 1] if len(xs) > 1 else xs[0]
        ttfts = [r["ttft_s"] for r in good]
        tpots = [r["tpot_s"] for r in good]
        print(f"in={in_len:5d} out={out_len:5d} c={conc:3d} | ok={len(good)}/{len(rows)} "
              f"TTFT p50={p(ttfts,50):.3f}s p99={p(ttfts,99):.3f}s | "
              f"TPOT p50={p(tpots,50)*1000:.1f}ms p99={p(tpots,99)*1000:.1f}ms", flush=True)
    else:
        print(f"in={in_len} out={out_len} c={conc} | 全部失敗：{rows[0].get('error') if rows else ''}", flush=True)


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="例如 http://localhost:18000")
    ap.add_argument("--gpu", required=True, help="標記用，例如 rtx5060 / rtx4090")
    ap.add_argument("--in-lens", type=parse_list, default=parse_list("128,512,1024,2048"))
    ap.add_argument("--out-lens", type=parse_list, default=parse_list("64,256"))
    ap.add_argument("--concurrency", type=parse_list, default=parse_list("1,4,16"))
    ap.add_argument("--requests-per-point", type=int, default=32)
    ap.add_argument("--vocab-hi", type=int, default=30000, help="隨機 token id 上限（需小於模型詞表大小）")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--max-model-len", type=int, default=4096, help="跳過 in+out 超過此值的組合")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="輸出 CSV 路徑")
    args = ap.parse_args()
    random.seed(args.seed)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        model = await get_model(session, args.url)
        print(f"model={model} gpu={args.gpu}")
        # 暖機
        await one_request(session, args.url, model, 32, 8, args.vocab_hi, args.timeout)
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for in_len in args.in_lens:
                for out_len in args.out_lens:
                    if in_len + out_len > args.max_model_len:
                        print(f"skip in={in_len} out={out_len}（超過 max-model-len）")
                        continue
                    for conc in args.concurrency:
                        await run_point(session, args, model, in_len, out_len, conc, writer)
                        f.flush()
    print(f"done → {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
