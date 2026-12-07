"""serving/fake_vllm.py 的檢查：c=1 的 TTFT/TPOT 跟參數對得上；KV 不夠時會搶佔但每筆仍吐滿 token、不重複；
改寫成增量計算的 step_plan、features、apply 跟舊版（逐次重算 used_blocks、loop 裡的更新）逐步一樣。"""
import asyncio
import random
import sys
from pathlib import Path

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "profiling"))
import fake_vllm  # noqa: E402
from sweep import make_connector, one_request  # noqa: E402


def ref_step_plan(eng) -> dict[int, int]:
    """2026-12-07 版的 step_plan（每次重算 used_blocks，O(n²)），當對照。"""
    a, budget, grant = eng.a, eng.a.max_num_batched_tokens, {}
    for s in list(eng.running):
        if s not in eng.running or s.done < s.need or budget == 0:
            continue
        grant[s.rid] = 1
        while eng.used_blocks(grant) > eng.blocks:
            v = eng.running[-1]
            grant.pop(v.rid, None)
            eng.preempt(v)
            if v is s:
                break
        if s in eng.running:
            budget -= 1
    for s in eng.running:
        if s.done < s.need and budget > 0:
            grant[s.rid] = k = min(budget, s.need - s.done)
            if eng.used_blocks(grant) <= eng.blocks:
                budget -= k
            else:
                del grant[s.rid]
    while eng.waiting and budget > 0 and len(eng.running) < a.max_num_seqs:
        s = eng.waiting[0]
        eng.running.append(s)
        grant[s.rid] = k = min(budget, s.need - s.done)
        if eng.used_blocks(grant) > eng.blocks:
            eng.running.pop()
            del grant[s.rid]
            break
        eng.waiting.popleft()
        budget -= k
    return grant


def ref_apply(eng, grant):
    """2026-12-07 版 loop() 裡一步做完後的更新（當對照）；回傳 (old n_pre, old n_dec, 吐出 token 的 (rid, out, 是否結束))。"""
    by_id = {s.rid: s for s in eng.running}
    n_pre = sum(k for rid, k in grant.items() if by_id[rid].done < by_id[rid].need)
    n_dec = len(grant) - sum(1 for rid in grant if by_id[rid].done < by_id[rid].need)
    emitted = []
    for rid, k in grant.items():
        s = by_id[rid]
        if s not in eng.running:
            continue
        s.kv += k
        if s.done < s.need:
            s.done += k
            if s.done < s.need:
                continue
        s.out += 1
        fin = s.out >= s.max_tokens
        if fin:
            eng.running.remove(s)
        emitted.append((s.rid, s.out, fin))
    return n_pre, n_dec, emitted


def state(eng):
    return ([(s.rid, s.need, s.done, s.kv, s.out) for s in eng.running],
            [(s.rid, s.need, s.done, s.kv, s.out) for s in eng.waiting], eng.preemptions)


def test_step_plan_matches_reference(n_trials=40, n_steps=400):
    """隨機負載（小 KV、常搶佔）：兩個引擎收一樣的請求，一個用新的 step_plan、一個用舊的，每步的分配與狀態都要一樣。"""
    a = fake_vllm.parser().parse_args(["--kv-tokens", "1024", "--block-size", "16", "--max-num-seqs", "6",
                                       "--max-num-batched-tokens", "200"])
    n_preempt = 0
    for trial in range(n_trials):
        rng = random.Random(trial)
        new, old = fake_vllm.Engine(a), fake_vllm.Engine(a)
        for _ in range(n_steps):
            for _ in range(rng.choice((0, 0, 1, 2))):
                p, m = rng.randint(1, 300), rng.randint(1, 120)
                new.submit(p, m)
                old.submit(p, m)
            g_new, g_old = new.step_plan(), ref_step_plan(old)
            assert g_new == g_old, (trial, g_new, g_old)
            assert state(new) == state(old)
            f = new.features(g_new)
            em_new = [(x.rid, x.out, fin) for x, fin in new.apply(g_new)]
            n_pre, n_dec, em_old = ref_apply(old, g_old)
            assert f[1:3] == (n_pre, n_dec), (f, n_pre, n_dec)
            assert em_new == em_old and state(new) == state(old)
        n_preempt += new.preemptions
    assert n_preempt > 100, n_preempt  # 真的有測到搶佔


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
    test_step_plan_matches_reference()
    test_single()
    test_preempt()
    print("OK  (新舊 step_plan 在隨機負載下逐步一樣；c=1 的 TTFT/TPOT 跟參數一致；KV 不夠時有搶佔，12 筆都完整吐出 256 個 token)")
