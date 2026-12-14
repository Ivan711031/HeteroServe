#!/usr/bin/env python3
"""loadgen.py 的自我檢查：用 test_sweep.py 的假 vLLM server，重播一段小 trace、跑一段 Poisson。

用法：.venv/bin/python profiling/test_loadgen.py   （約 5 秒，全部通過時印 OK）
"""
import asyncio
import csv
import json
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import loadgen  # noqa: E402
from test_sweep import FIRST, start_mock  # noqa: E402

# Azure 格式（TIMESTAMP 有 7 位小數）；第 4 筆 in+out 超過 --max-model-len 64；第 6 筆在 duration 之外
TRACE = """TIMESTAMP,ContextTokens,GeneratedTokens
2023-11-16 18:15:46.0000000,10,3
2023-11-16 18:15:46.2000000,20,4
2023-11-16 18:15:46.6000000,30,2
2023-11-16 18:15:47.0000000,100,10
2023-11-16 18:15:47.4000000,5,3
2023-11-16 18:15:58.0000000,5,3
"""


async def main():
    runner, port = await start_mock()
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as d:
        trace = Path(d) / "trace.csv"
        trace.write_text(TRACE)
        out = Path(d) / "t.csv"
        await loadgen.main(["--url", url, "--gpu", "mock", "--trace", str(trace), "--speed", "2",
                            "--duration", "5", "--max-model-len", "64", "--metrics-interval", "0.05",
                            "--out", str(out)])
        rows = sorted(csv.DictReader(out.open()), key=lambda r: int(r["req_idx"]))
        mrows = list(csv.DictReader(out.with_name("t_metrics.csv").open()))
        meta = json.loads(out.with_name("t_meta.json").read_text())

        out2 = Path(d) / "p.csv"
        await loadgen.main(["--url", url, "--gpu", "mock", "--rate", "20", "--classes", "8:2,16:3:3",
                            "--duration", "2", "--out", str(out2)])
        prow = list(csv.DictReader(out2.open()))

        # --start-at：未來的時刻 → 等到那時才開始；已經過了 → 立刻開始，記下晚了多少
        starts = {}
        for name, start_at in (("future", time.time() + 1.0), ("past", time.time() - 5.0)):
            o = Path(d) / f"{name}.csv"
            await loadgen.main(["--url", url, "--gpu", "mock", "--rate", "5", "--classes", "8:2",
                                "--duration", "0.5", "--start-at", str(start_at), "--out", str(o)])
            starts[name] = (start_at, json.loads(o.with_name(f"{name}_meta.json").read_text()))
    await runner.cleanup()

    # 1. trace 重播：duration 外的不送；--speed 2 讓排定時間減半；送出時間準
    assert [float(r["sched_s"]) for r in rows] == [0.0, 0.1, 0.3, 0.5, 0.7], [r["sched_s"] for r in rows]
    assert max(float(r["lag_s"]) for r in rows) < 0.02, [r["lag_s"] for r in rows]
    # 2. 超過 max-model-len 的輸入截短（100 → 64 - 10 = 54），筆數記在 meta
    assert (rows[3]["in_len"], rows[3]["in_len_orig"], meta["n_clipped_to_max_model_len"]) == ("54", "100", 1)
    assert len(meta["trace_sha256"]) == 64 and meta["n_requests"] == 5
    # 3. 量測沿用 sweep.one_request
    for r in rows:
        assert r["ok"] == "1" and r["out_tokens"] == r["out_len"], r
        assert FIRST <= float(r["ttft_s"]) < FIRST + 0.025, r["ttft_s"]
    # 4. metrics 時間序列
    assert len(mrows) >= 2 and all(m["t"] for m in mrows) and max(float(m["vllm:num_requests_running"]) for m in mrows) >= 1
    # 5. Poisson：平均 40 筆（±4σ ≈ ±25），權重 1:3，同一 seed 結果相同
    assert 15 <= len(prow) <= 65, len(prow)
    plan = loadgen.poisson(20, [(8, 2, 1.0), (16, 3, 3.0)], 2000, random.Random(0))
    share = sum(1 for _, i, _ in plan if i == 16) / len(plan)
    assert abs(share - 0.75) < 0.02 and abs(len(plan) / 2000 - 20) < 0.5, (share, len(plan))
    assert plan[:100] == loadgen.poisson(20, [(8, 2, 1.0), (16, 3, 3.0)], 2000, random.Random(0))[:100]
    # 6. --start-at
    at, m = starts["future"]
    assert m["start_at"] == at and 0 <= m["t0_epoch"] - at < 0.1 and abs(m["start_late_s"] - (m["t0_epoch"] - at)) < 1e-9, m
    at, m = starts["past"]
    assert m["start_late_s"] >= 5 and m["t0_epoch"] - at >= 5, m
    print("OK")


if __name__ == "__main__":
    asyncio.run(main())
