#!/usr/bin/env python3
"""本機用的 vLLM 模擬器：OpenAI 相容的 /v1/completions（串流）+ /metrics，內部用 continuous batching 的步進模型。

只用來在送上叢集前驗證工具（profiling/capacity.py、profiling/fleet.py、路由器），**結果不是實測，不能當數據**。
介面跟 vLLM 0.29 的 OpenAI server 對得上 profiling/sweep.py 用到的部分：/v1/models、/version、/metrics
（vllm:kv_cache_usage_perc、num_requests_running/waiting、num_preemptions_total、cache_config_info）、
串流 chunk 裡的 token_ids 與最後的 usage。

步進模型（每一步 = vLLM 一次 forward）：
  - 預算 max_num_batched_tokens：先給每個在 decode 的請求 1 個 token，剩下的依 FCFS 給 prefill（chunked prefill）。
  - 新請求要等 KV 夠放下這一步的 prefill chunk、而且 running < max_num_seqs 才進場。
  - decode 要新的 KV block 但沒有空位時，搶佔最晚進場的請求（recompute：回到 waiting 最前面、從頭 prefill）。
  - 一步的時間 = step_base + prefill_token × prefill_tokens + decode_seq × decode_seqs（秒），除以 speed。
  - prefill 做完的那一步吐出第一個 token，之後每步一個。
預設參數大致照 5060 的 c=1 量測（TTFT 21 ms@128 → 272 ms@3072、TPOT ≈ 9.5 ms，docs/research_log.md），
4090 用 --speed 3.7、--kv-tokens 595520。

用法：
  python serving/fake_vllm.py --port 18001 --gpu rtx5060
  python serving/fake_vllm.py --port 18002 --gpu rtx4090 --speed 3.7 --kv-tokens 595520
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass, field

from aiohttp import web


@dataclass
class Seq:
    rid: int
    prompt: int
    max_tokens: int
    q: asyncio.Queue = field(default_factory=asyncio.Queue)
    need: int = 0  # 要 prefill 的 token 數：prompt；被搶佔後 = prompt + 已吐出的 token（recompute）
    done: int = 0  # need 裡已算完的
    kv: int = 0  # 佔用的 KV token 數
    out: int = 0  # 已吐出的 token（不會變少，所以不會重複送）


class Engine:
    def __init__(self, a):
        self.a = a
        self.blocks = a.kv_tokens // a.block_size
        self.waiting: deque[Seq] = deque()
        self.running: list[Seq] = []
        self.preemptions = 0
        self.wake = asyncio.Event()
        self.next_id = 0

    def used_blocks(self, grant: dict | None = None) -> int:
        bs, g = self.a.block_size, grant or {}
        return sum(-(-(s.kv + g.get(s.rid, 0)) // bs) for s in self.running)

    def preempt(self, s: Seq):
        self.running.remove(s)
        s.need, s.done, s.kv = s.prompt + s.out, 0, 0
        self.waiting.appendleft(s)
        self.preemptions += 1

    def step_plan(self) -> dict[int, int]:
        """這一步每個請求拿到幾個 token；會改 waiting/running（進場、搶佔）。"""
        a, budget, grant = self.a, self.a.max_num_batched_tokens, {}
        for s in list(self.running):  # decode：每個 1 token；KV 不夠就從最晚進場的開始搶佔
            if s not in self.running or s.done < s.need or budget == 0:
                continue
            grant[s.rid] = 1
            while self.used_blocks(grant) > self.blocks:
                v = self.running[-1]
                grant.pop(v.rid, None)
                self.preempt(v)
                if v is s:
                    break
            if s in self.running:
                budget -= 1
        for s in self.running:  # 進行中的 prefill（chunked）
            if s.done < s.need and budget > 0:
                grant[s.rid] = k = min(budget, s.need - s.done)
                if self.used_blocks(grant) <= self.blocks:
                    budget -= k
                else:
                    del grant[s.rid]
        while self.waiting and budget > 0 and len(self.running) < a.max_num_seqs:  # 新請求進場（FCFS）
            s = self.waiting[0]
            self.running.append(s)
            grant[s.rid] = k = min(budget, s.need - s.done)
            if self.used_blocks(grant) > self.blocks:
                self.running.pop()
                del grant[s.rid]
                break
            self.waiting.popleft()
            budget -= k
        return grant

    async def loop(self):
        a = self.a
        while True:
            if not self.running and not self.waiting:
                self.wake.clear()
                await self.wake.wait()
            grant = self.step_plan()
            if not grant:  # 沒有人能動（KV 全被進行中的 prefill 佔住）：讓出一下
                await asyncio.sleep(0.001)
                continue
            by_id = {s.rid: s for s in self.running}
            n_pre = sum(k for rid, k in grant.items() if by_id[rid].done < by_id[rid].need)
            n_dec = len(grant) - sum(1 for rid in grant if by_id[rid].done < by_id[rid].need)
            await asyncio.sleep((a.step_base + a.prefill_token * n_pre + a.decode_seq * n_dec) / a.speed)
            for rid, k in grant.items():
                s = by_id[rid]
                if s not in self.running:  # 這一步裡斷線的
                    continue
                s.kv += k
                if s.done < s.need:
                    s.done += k
                    if s.done < s.need:
                        continue  # prefill 還沒做完，不吐 token
                s.out += 1  # prefill 做完的那一步、或 decode 的一步，吐一個 token
                s.q.put_nowait(s.out)
                if s.out >= s.max_tokens:
                    self.running.remove(s)
                    s.q.put_nowait(None)

    def submit(self, prompt: int, max_tokens: int) -> Seq:
        s = Seq(self.next_id, prompt, max_tokens, need=prompt)
        self.next_id += 1
        self.waiting.append(s)
        self.wake.set()
        return s


def make_app(a) -> web.Application:
    eng = Engine(a)
    app = web.Application()

    async def start(_app):
        _app["task"] = asyncio.create_task(eng.loop())

    async def models(_):
        return web.json_response({"data": [{"id": a.model}]})

    async def version(_):
        return web.json_response({"version": f"fake-{a.gpu}"})

    async def metrics(_):
        used = eng.used_blocks()
        lines = [f'vllm:cache_config_info{{block_size="{a.block_size}",num_gpu_blocks="{eng.blocks}"}} 1.0',
                 f"vllm:kv_cache_usage_perc {used / eng.blocks:.6f}",
                 f"vllm:num_requests_running {len(eng.running)}",
                 f"vllm:num_requests_waiting {len(eng.waiting)}",
                 f"vllm:num_preemptions_total {eng.preemptions}",
                 "vllm:prefix_cache_hits_total 0"]
        return web.Response(text="\n".join(lines) + "\n")

    async def completions(req: web.Request):
        body = await req.json()
        p = body["prompt"]
        n_prompt = len(p) if isinstance(p, list) else max(1, len(str(p)) // 4)
        max_tokens = int(body.get("max_tokens", 16))
        if n_prompt + max_tokens > a.max_model_len:
            return web.json_response({"error": "too long"}, status=400)
        s = eng.submit(n_prompt, max_tokens)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        try:
            while (tok := await s.q.get()) is not None:
                chunk = {"choices": [{"index": 0, "text": "x", "token_ids": [tok]}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
            usage = {"prompt_tokens": n_prompt, "completion_tokens": max_tokens}
            await resp.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\ndata: [DONE]\n\n".encode())
        except (ConnectionResetError, asyncio.CancelledError):
            if s in eng.running:
                eng.running.remove(s)
            elif s in eng.waiting:
                eng.waiting.remove(s)
            raise
        return resp

    app.on_startup.append(start)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/version", version)
    app.router.add_get("/health", lambda _: web.Response(text="ok"))
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/completions", completions)
    app["engine"] = eng
    return app


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18001)
    ap.add_argument("--gpu", default="rtx5060")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--speed", type=float, default=1.0, help="所有步進時間除以這個數")
    ap.add_argument("--kv-tokens", type=int, default=82944)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--step-base", type=float, default=0.009, help="一步的固定時間（秒）")
    ap.add_argument("--prefill-token", type=float, default=0.000085, help="每個 prefill token 的時間（秒）")
    ap.add_argument("--decode-seq", type=float, default=0.00003, help="每個 decode 請求的時間（秒）")
    return ap


if __name__ == "__main__":
    args = parser().parse_args()
    web.run_app(make_app(args), host=args.host, port=args.port, print=None)
