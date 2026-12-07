"""serving/fake_vllm.py 的檢查：c=1 的 TTFT/TPOT 跟參數對得上；KV 不夠時會搶佔但每筆仍吐滿 token、不重複。"""
import asyncio
import sys
from pathlib import Path

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "profiling"))
import fake_vllm  # noqa: E402
from sweep import make_connector, one_request  # noqa: E402


async def serve(argv):
    a = fake_vllm.parser().parse_args(["--port", "0", *argv])
    runner = web.AppRunner(fake_vllm.make_app(a))
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


async def _single():
    runner, url = await serve(["--speed", "10"])  # 時間縮小 10 倍，測試比較快
    try:
        async with aiohttp.ClientSession(connector=make_connector()) as s:
            r128 = await one_request(s, url, "m", 128, 32, 30000, 30)
            r3072 = await one_request(s, url, "m", 3072, 8, 30000, 30)
    finally:
        await runner.cleanup()
    # 128：一步 prefill（9 ms + 128 × 0.085 ms），3072：兩步 chunk（2048 + 1024）；都 /10
    assert abs(r128["ttft_s"] - (0.009 + 128 * 0.000085) / 10) < 0.004, r128
    assert abs(r3072["ttft_s"] - (2 * 0.009 + 3072 * 0.000085) / 10) < 0.006, r3072
    assert abs(r128["tpot_s"] - (0.009 + 0.00003) / 10) < 0.0015, r128
    assert r128["out_tokens"] == 32 and r128["ok"] == 1 and not r128["error"]


async def _preempt():
    runner, url = await serve(["--speed", "20", "--kv-tokens", "4096"])  # 很小的 KV：一定會搶佔
    try:
        async with aiohttp.ClientSession(connector=make_connector()) as s:
            rs = await asyncio.gather(*(one_request(s, url, "m", 512, 256, 30000, 60) for _ in range(12)))
            eng = runner.app["engine"]
    finally:
        await runner.cleanup()
    assert eng.preemptions > 0
    assert all(r["ok"] == 1 and r["out_tokens"] == 256 and not r["error"] for r in rs), rs


def test_single():
    asyncio.run(_single())


def test_preempt():
    asyncio.run(_preempt())


if __name__ == "__main__":
    test_single()
    test_preempt()
    print("OK  (c=1 的 TTFT/TPOT 跟參數一致；KV 不夠時有搶佔，12 筆都完整吐出 256 個 token)")
