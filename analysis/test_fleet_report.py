#!/usr/bin/env python3
"""analysis/fleet_report.py 的檢查：多輪對話的分桶、2.3 的 sticky 比例與前綴快取命中率（< 1 秒）。
用法：python analysis/test_fleet_report.py"""
import csv
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fleet_report  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    plan = {"x": {"rtx5060": {"256": 1.0, "3072": 0.0}, "rtx4090": {"256": 0.0, "3072": 1.0}}}
    (d / "r5_hetero_meta.json").write_text(json.dumps(dict(duration=10, t0_epoch=1, plan=plan)))
    rows = [  # in_len 不在格點上（多輪對話）：300 → 256、2900 → 3072
        dict(in_len=300, out_len=10, ok=1, ttft_s=0.1, tpot_s=0.01, gpu_type="rtx5060", lag_s=0, error="", route=""),
        dict(in_len=2900, out_len=10, ok=1, ttft_s=0.2, tpot_s=0.01, gpu_type="rtx5060", lag_s=0, error="", route="sticky"),
        dict(in_len=2950, out_len=10, ok=1, ttft_s=0.4, tpot_s=0.01, gpu_type="rtx4090", lag_s=0, error="", route="migrate"),
        dict(in_len=3000, out_len=10, ok=1, ttft_s=0.6, tpot_s=0.01, gpu_type="rtx4090", lag_s=0, error="", route="migrate+spill"),
    ]
    with open(d / "r5_hetero.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    h, q = "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"
    with open(d / "r5_hetero_metrics.csv", "w", newline="") as f:  # t0 之後兩台：hits 增量 30 + 10、queries 增量 100 + 60
        w = csv.DictWriter(f, fieldnames=["backend", "t", h, q])
        w.writeheader()
        w.writerows([{"backend": 0, "t": 0, h: 0, q: 0},  # 暖身段（t < t0 = 1），不算
                     {"backend": 0, "t": 1, h: 5, q: 50}, {"backend": 0, "t": 2, h: 35, q: 150},
                     {"backend": 1, "t": 1, h: "", q: ""}, {"backend": 1, "t": 2, h: 0, q: 0},
                     {"backend": 1, "t": 3, h: 10, q: 60}])
    fleet_report.main([str(d)])
    s = next(csv.DictReader(open(d / "summary.csv")))
    assert s["att_256"] and s["att_3072"] and "att_300" not in s, s
    assert s["n_B"] == "3" and float(s["sticky_share"]) == round(1 / 3, 4) and float(s["ttft_p50_B"]) == 0.4, s
    assert float(s["prefix_hit"]) == 0.25, s  # (30 + 10) / (100 + 60)
    assert float(s["rate_real"]) == 0.4 and float(s["ttft_p95"]) == 0.6, s
print("OK  (多輪對話的分桶、sticky 比例、B 類輪次的 TTFT 中位數、前綴快取命中率)")
