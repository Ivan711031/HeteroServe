#!/usr/bin/env python3
"""sweep.py 的自我檢查：對假的 vLLM server 跑一次小掃描，確認量測邏輯。

假 server 照 vLLM v0.32.0 completion 串流的格式回應（vllm/entrypoints/openai/completion/serving.py）：
每個 token 一個 chunk，帶 token_ids；第一個 token 模擬不完整的 UTF-8 片段，text 是空字串。

用法：.venv/bin/python profiling/test_sweep.py   （約 3 秒，全部通過時印 OK）
"""
import asyncio
import csv
import json
import sys
import tempfile
from pathlib import Path

from aiohttp import web

sys.path.insert(0, str(Path(__file__).parent))
import sweep  # noqa: E402

FIRST, ITL = 0.20, 0.05  # 假 server 的首 token 延遲與 token 間隔（秒）


def make_app() -> web.Application:
    state = {"running": 0, "done": 0}

    async def models(_):
        return web.json_response({"data": [{"id": "mock"}]})

    async def version(_):
        return web.json_response({"version": "mock-0"})

    async def metrics(_):
        return web.Response(text="\n".join([
            "# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig",
            'vllm:cache_config_info{block_size="16",engine="0",num_gpu_blocks="100"} 1.0',
            f'vllm:num_requests_running{{engine="0",model_name="mock"}} {float(state["running"])}',
            'vllm:num_requests_waiting{engine="0",model_name="mock"} 0.0',
            f'vllm:kv_cache_usage_perc{{engine="0",model_name="mock"}} {0.1 * state["running"]}',
            f'vllm:num_preemptions_total{{engine="0",model_name="mock"}} {float(state["done"])}',
            'vllm:prefix_cache_hits_total{engine="0",model_name="mock"} 0.0',
        ]) + "\n")

    async def completions(req):
        body = await req.json()
        n = body["max_tokens"]
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        state["running"] += 1
        try:
            await asyncio.sleep(FIRST)
            for i in range(n):
                if i:
                    await asyncio.sleep(ITL)
                choice = {"index": 0, "text": "" if i == 0 else "x", "token_ids": [1000 + i],
                          "finish_reason": "length" if i == n - 1 else None}
                if i == 0:
                    choice["prompt_token_ids"] = body["prompt"]
                await resp.write(f"data: {json.dumps({'choices': [choice]})}\n\n".encode())
            usage = {"prompt_tokens": len(body["prompt"]), "completion_tokens": n}
            await resp.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
        finally:
            state["running"] -= 1
            state["done"] += 1  # 拿「完成數」當 preemption counter，用來檢查 delta 的算法
        return resp

    app = web.Application()
    app.add_routes([web.get("/v1/models", models), web.get("/version", version),
                    web.get("/metrics", metrics), web.post("/v1/completions", completions)])
    return app


async def start_mock() -> tuple[web.AppRunner, int]:
    runner = web.AppRunner(make_app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]


async def main():
    runner, port = await start_mock()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "p.csv"
        await sweep.main(["--url", f"http://127.0.0.1:{port}", "--gpu", "mock",
                          "--in-lens", "16", "--out-lens", "5", "--concurrency", "1,4",
                          "--requests-per-point", "2", "--rounds", "3", "--metrics-interval", "0.05",
                          "--out", str(out)])
        rows = list(csv.DictReader(out.open()))
        points = {p["concurrency"]: p for p in csv.DictReader(out.with_name("p_points.csv").open())}
        meta = json.loads(out.with_name("p_meta.json").read_text())
    await runner.cleanup()

    # 1. 請求數 = max(requests_per_point, rounds × 並發數)，並發數標記是真的
    c1 = [r for r in rows if r["concurrency"] == "1"]
    c4 = sorted((r for r in rows if r["concurrency"] == "4"), key=lambda r: int(r["req_idx"]))
    assert (len(c1), len(c4)) == (3, 12), (len(c1), len(c4))
    assert max(int(r["inflight"]) for r in c4) == 4
    assert [r["phase"] for r in c4] == ["ramp"] * 4 + ["steady"] * 4 + ["drain"] * 4
    # 2. text 為空的第一個 token 也要算：TTFT ≈ FIRST（舊版會量成 FIRST + ITL）
    for r in rows:
        assert (r["ok"], r["out_tokens"], r["error"]) == ("1", "5", ""), r
        assert FIRST <= float(r["ttft_s"]) < FIRST + ITL / 2, r["ttft_s"]
        assert abs(float(r["tpot_s"]) - ITL) < ITL / 2, r["tpot_s"]
    # 3. server 端指標：counter 取差值（= 這個點完成的請求數），gauge 取最大值
    assert float(points["4"]["preemptions"]) == 12, points["4"]
    assert float(points["4"]["running_max"]) >= 2 and float(points["4"]["kv_usage_max"]) > 0, points["4"]
    # 4. metadata
    assert meta["server_version"] == "mock-0" and meta["cache_config_info"]["num_gpu_blocks"] == "100", meta
    print("OK")


if __name__ == "__main__":
    asyncio.run(main())
