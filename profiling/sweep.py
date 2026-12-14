#!/usr/bin/env python3
"""第 2 步：單卡 profiling 掃描。

對一個 vLLM OpenAI 相容端點，掃描 (輸入長度, 輸出長度, 並發數) 的組合，
量測每筆請求的 TTFT、TPOT、E2E latency，輸出成 CSV。

- 輸入長度用隨機 token id 精確控制（vLLM 的 /v1/completions 接受 token id list）。
- 輸出長度用 max_tokens + ignore_eos 固定。
- 每個組合在指定並發下 closed-loop 送出 max(--requests-per-point, --rounds × 並發數) 筆請求，
  所以每個 worker 至少跑 --rounds 輪，並發數標記才會是真的。
- token 的時間點以 chunk 裡的 token_ids 為準（return_token_ids）。vLLM 在 token 是不完整的
  UTF-8 片段時會送 text="" 的 chunk，只看 text 會漏掉 token、把 TTFT 算長。
- 每筆請求標記 phase：最先送出的 c 筆是 ramp（同時湧入），最後 c 筆是 drain（並發逐漸下降），
  中間是 steady。分析時只用 steady。
- 每個組合執行期間定時讀 /metrics，記錄 KV 使用率、running / waiting 數、preemption 次數。

輸出（以 --out results/profile_rtx5060.csv 為例）：
  results/profile_rtx5060.csv         每筆請求一列
  results/profile_rtx5060_points.csv  每個組合一列（server 端指標）
  results/profile_rtx5060_meta.json   指令、時間、vLLM 版本、KV cache 設定（num_gpu_blocks 等）

用法：
  python profiling/sweep.py --url http://localhost:18000 --gpu rtx5060 \
      --in-lens 128,512,1024,2048,3072 --out-lens 64,256,1024 \
      --concurrency 1,4,16,64 --rounds 4 \
      --out results/profile_rtx5060.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

FIELDS = [
    "gpu", "model", "in_len", "out_len", "concurrency", "req_idx", "phase", "inflight",
    "ok", "ttft_s", "tpot_s", "e2e_s", "out_tokens", "start_ts", "error",
]
POINT_FIELDS = [
    "gpu", "model", "in_len", "out_len", "concurrency", "n_requests", "n_ok", "wall_s",
    "kv_usage_max", "running_max", "waiting_max", "preemptions", "prefix_cache_hits", "metric_samples",
]
# 讀 /metrics 時要的指標。Prometheus 的 counter 會加上 _total。
METRICS = ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting",
           "vllm:num_preemptions_total", "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total")


# 連線設定（2026-11-25 查到的兩個問題，見 docs/research_log.md）：
# 1. 叢集的 DNS 很慢（p50 0.3–0.9 秒，還有 5 / 10 / 15 秒的逾時），每開一條新連線都要查一次，
#    並發數變大時新開的連線會卡好幾秒。→ DNS 結果一直沿用（ttl_dns_cache=None），只在開頭查一次。
# 2. vLLM（uvicorn）閒置 5 秒就關掉 keep-alive 連線，aiohttp 預設 15 秒內都會重用，連線池又是先進先出
#    （拿閒置最久的那條）：高並發之後接低並發時，約 5 秒後會拿到 server 正在關的連線 → ServerDisconnectedError。
#    → client 閒置 3 秒就先丟掉連線。
CLIENT_KEEPALIVE_S = 3.0


def make_connector() -> aiohttp.TCPConnector:
    return aiohttp.TCPConnector(limit=0, ttl_dns_cache=None, keepalive_timeout=CLIENT_KEEPALIVE_S)


def parse_list(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


async def get_json(session, url: str) -> dict:
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
            return await r.json()
    except Exception:  # noqa: BLE001  （舊版 server 可能沒有這個端點）
        return {}


async def model_id(session, url: str, wait: float = 180.0) -> str:
    """The served model's id. Retries for up to `wait` seconds: right after an overloaded run vLLM can take more
    than get_json's 10 s to answer, and a single failed lookup used to end a whole capacity search."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait
    while True:
        data = (await get_json(session, f"{url}/v1/models")).get("data")
        if data:
            return data[0]["id"]
        if loop.time() >= deadline:
            raise RuntimeError(f"{url}/v1/models gave no model within {wait:.0f} s")
        await asyncio.sleep(5)


async def get_metrics_text(session, url: str) -> str:
    try:
        async with session.get(f"{url}/metrics", timeout=aiohttp.ClientTimeout(total=5)) as r:
            return await r.text()
    except Exception:  # noqa: BLE001
        return ""


def parse_metrics(text: str) -> dict[str, float]:
    """KV 使用率取各 engine 的最大值，其餘（數量、counter）各 engine 相加。"""
    vals: dict[str, float] = {}
    for line in text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name not in METRICS:
            continue
        v = float(line.rsplit(" ", 1)[1])
        vals[name] = max(vals.get(name, v), v) if name == "vllm:kv_cache_usage_perc" else vals.get(name, 0.0) + v
    return vals


def cache_config(text: str) -> dict[str, str]:
    """vllm:cache_config_info 的 label（num_gpu_blocks、block_size……），KV 容量 = 兩者相乘。"""
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            return dict(re.findall(r'(\w+)="([^"]*)"', line))
    return {}


async def sample_metrics(session, url: str, interval: float, stop: asyncio.Event) -> list[dict]:
    """每 interval 秒讀一次 /metrics，直到 stop 被設定；結束時再讀最後一次。"""
    samples = []
    while True:
        samples.append({"t": time.time(), **parse_metrics(await get_metrics_text(session, url))})
        try:
            await asyncio.wait_for(stop.wait(), interval)
        except asyncio.TimeoutError:
            continue
        samples.append({"t": time.time(), **parse_metrics(await get_metrics_text(session, url))})
        return samples


async def one_request(session, url, model, in_len, out_len, vocab_hi, timeout, prompt=None, out_ids=None):
    """prompt = token id 的 list；None = 亂數 in_len 個（fleet.py 的多輪對話要自己給，前綴才接得上）。
    out_ids = list 時，把生成的 token id 依序加進去（多輪對話的下一輪要帶真的回答，vLLM 的前綴快取才會命中）。"""
    prompt = prompt or [random.randint(1000, vocab_hi) for _ in range(in_len)]
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": out_len,
        "min_tokens": out_len,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    t0 = time.perf_counter()
    start_ts = time.time()
    first = last = None
    n_tok = 0
    usage_tokens = None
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
                    usage_tokens = chunk["usage"].get("completion_tokens")
                for choice in chunk.get("choices") or []:
                    ids = choice.get("token_ids")
                    if out_ids is not None and ids:
                        out_ids.extend(ids)
                    k = len(ids) if ids is not None else 1  # 沒有 token_ids 的舊版 server：一個 chunk 算一個 token
                    if k:
                        last = time.perf_counter()
                        first = last if first is None else first
                        n_tok += k
    except Exception as e:  # noqa: BLE001
        return dict(ok=0, error=repr(e)[:200], start_ts=start_ts)

    if first is None:
        return dict(ok=0, error="no tokens", start_ts=start_ts)
    n = usage_tokens or n_tok
    tpot = (last - first) / (n - 1) if n > 1 else 0.0
    err = "" if usage_tokens in (None, n_tok) else f"usage={usage_tokens} but counted {n_tok} tokens"
    return dict(ok=1, ttft_s=first - t0, tpot_s=tpot, e2e_s=last - t0,
                out_tokens=n, start_ts=start_ts, error=err)


async def run_point(session, args, model, in_len, out_len, conc, writer, pwriter):
    n = max(args.requests_per_point, args.rounds * conc)
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(n):
        queue.put_nowait(i)
    rows = []
    inflight = 0

    async def worker():
        nonlocal inflight
        while True:
            try:
                idx = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            inflight += 1
            at_start = inflight
            try:
                res = await one_request(session, args.url, model, in_len, out_len,
                                        args.vocab_hi, args.timeout)
            finally:
                inflight -= 1
            phase = "ramp" if idx < conc else "drain" if idx >= n - conc else "steady"
            row = dict(gpu=args.gpu, model=model, in_len=in_len, out_len=out_len, concurrency=conc,
                       req_idx=idx, phase=phase, inflight=at_start, **res)
            writer.writerow(row)
            rows.append(row)

    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_metrics(session, args.url, args.metrics_interval, stop))
    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(conc)))
    wall = time.perf_counter() - t0
    stop.set()
    samples = await sampler

    def peak(name):
        xs = [s[name] for s in samples if name in s]
        return max(xs) if xs else ""

    def delta(name):
        xs = [s[name] for s in samples if name in s]
        return xs[-1] - xs[0] if xs else ""

    good = [r for r in rows if r["ok"]]
    pwriter.writerow(dict(
        gpu=args.gpu, model=model, in_len=in_len, out_len=out_len, concurrency=conc,
        n_requests=n, n_ok=len(good), wall_s=round(wall, 3),
        kv_usage_max=peak("vllm:kv_cache_usage_perc"), running_max=peak("vllm:num_requests_running"),
        waiting_max=peak("vllm:num_requests_waiting"), preemptions=delta("vllm:num_preemptions_total"),
        prefix_cache_hits=delta("vllm:prefix_cache_hits_total"), metric_samples=len(samples)))

    steady = [r for r in good if r["phase"] == "steady"] or good  # 輪數太少沒有 steady 時退回全部
    if steady:
        def q(xs, p):  # p 分位數（最近秩）；樣本少時 p90 接近最大值，所以不印 p99
            xs = sorted(xs)
            return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]
        ttfts = [r["ttft_s"] for r in steady]
        tpots = [r["tpot_s"] for r in steady]
        print(f"in={in_len:5d} out={out_len:5d} c={conc:3d} | ok={len(good)}/{n} steady={len(steady)} | "
              f"TTFT p50={statistics.median(ttfts):.3f}s p90={q(ttfts, 90):.3f}s | "
              f"TPOT p50={statistics.median(tpots)*1000:.1f}ms p90={q(tpots, 90)*1000:.1f}ms | "
              f"KV max={peak('vllm:kv_cache_usage_perc')} preempt={delta('vllm:num_preemptions_total')}",
              flush=True)
    else:
        print(f"in={in_len} out={out_len} c={conc} | 全部失敗：{rows[0].get('error') if rows else ''}", flush=True)


async def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="例如 http://localhost:18000")
    ap.add_argument("--gpu", required=True, help="標記用，例如 rtx5060 / rtx4090")
    ap.add_argument("--in-lens", type=parse_list, default=parse_list("128,512,1024,2048"))
    ap.add_argument("--out-lens", type=parse_list, default=parse_list("64,256"))
    ap.add_argument("--concurrency", type=parse_list, default=parse_list("1,4,16"))
    ap.add_argument("--requests-per-point", type=int, default=32, help="每個組合至少送幾筆")
    ap.add_argument("--rounds", type=int, default=4, help="每個 worker 至少跑幾輪（請求數 ≥ rounds × 並發數）")
    ap.add_argument("--metrics-interval", type=float, default=1.0, help="讀 /metrics 的間隔（秒）")
    ap.add_argument("--vocab-hi", type=int, default=30000, help="隨機 token id 上限（需小於模型詞表大小）")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--max-model-len", type=int, default=4096, help="跳過 in+out 超過此值的組合")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="輸出 CSV 路徑")
    args = ap.parse_args(argv)
    random.seed(args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    points_path = out.with_name(out.stem + "_points.csv")
    meta_path = out.with_name(out.stem + "_meta.json")
    async with aiohttp.ClientSession(connector=make_connector()) as session:
        model = await model_id(session, args.url)
        meta = dict(date_utc_start=utc_now(), argv=sys.argv if argv is None else ["sweep.py", *argv],
                    args=vars(args), model=model,
                    server_version=(await get_json(session, f"{args.url}/version")).get("version"),
                    cache_config_info=cache_config(await get_metrics_text(session, args.url)),
                    python=platform.python_version(), client_platform=platform.platform())
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"model={model} gpu={args.gpu} vllm={meta['server_version']} "
              f"num_gpu_blocks={meta['cache_config_info'].get('num_gpu_blocks')} "
              f"block_size={meta['cache_config_info'].get('block_size')}")
        # 暖機
        await one_request(session, args.url, model, 32, 8, args.vocab_hi, args.timeout)
        with open(out, "w", newline="") as f, open(points_path, "w", newline="") as pf:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            pwriter = csv.DictWriter(pf, fieldnames=POINT_FIELDS)
            writer.writeheader()
            pwriter.writeheader()
            for in_len in args.in_lens:
                for out_len in args.out_lens:
                    if in_len + out_len > args.max_model_len:
                        print(f"skip in={in_len} out={out_len}（超過 max-model-len）")
                        continue
                    for conc in args.concurrency:
                        await run_point(session, args, model, in_len, out_len, conc, writer, pwriter)
                        f.flush()
                        pf.flush()
        meta["date_utc_end"] = utc_now()
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"done → {out}, {points_path.name}, {meta_path.name}")


if __name__ == "__main__":
    asyncio.run(main())
