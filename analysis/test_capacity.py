#!/usr/bin/env python3
"""HackMD 12/06 第一階段工具的檢查（不用 GPU；最後一項用本機模擬器，約 30 秒）。用法：python analysis/test_capacity.py

1. D18：失敗的請求在 p95 裡算 1e9 秒，不會因為線性內插碰到 ∞ 變成 nan；1 個 token 的請求不算 TPOT；暖機區間不算。
2. D19：搜尋會收斂到 5% 以內；全部不合格時停在 floor、C = 0；每個 SLO 最多 12 個速率。
3. solve_admission：λ = 0 的類別不算退回。
4. fleet_plan.build_from_capacity：5060 的 C = 0 時比值是 ∞、那一桶全給 4090；沒收斂的 C 會被拒絕。
5. fleet.py 的 hetero：嚴重超載時，在閘門等到結束的請求也要寫進結果（審查 2026-12-07 的 WRONG 1）。
"""
import asyncio
import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import estimate as E  # noqa: E402
import fleet_plan  # noqa: E402
import upper_bound as U  # noqa: E402

# 1
t0 = 1000.0
rows = [dict(sched_s=float(k), ok=1, ttft_s=0.1, tpot_s=0.01, out_tokens=64, start_ts=t0 + k, e2e_s=0.5)
        for k in range(40, 61)]
rows[-1].update(ok=0, ttft_s=None, tpot_s=None)
s = E.slo_p95(rows, 0.5, 0.05, t0, 60, 0.35, warmup=30)
assert s["n"] == 21 and not math.isnan(s["p95_ttft"]) and abs(s["p95_ttft"] - 0.1) < 1e-9, s
rows2 = rows[:-1] + [dict(sched_s=59.5, ok=1, ttft_s=0.1, tpot_s=9.0, out_tokens=1, start_ts=t0 + 59.5, e2e_s=0.1),
                     dict(sched_s=1.0, ok=0, ttft_s=None, tpot_s=None, out_tokens=None, start_ts=t0 + 1, e2e_s=None)]
s = E.slo_p95(rows2, 0.5, 0.05, t0, 60, 0.35, warmup=30)
assert s["p95_tpot"] == 0.01 and s["passed"], s  # 1-token 的 TPOT 不算；暖機裡的失敗不算

# 2
floor = 20 / 270
for truth, start in ((7.3, 2.0), (7.3, 50.0), (0.03, 2.0), (1e9, 1.0)):
    passed, r = {}, start
    while r is not None:
        passed[r] = r <= truth
        r = E.next_rate(passed, floor)
    c = E.capacity_from(passed, floor)
    if truth == 0.03:
        assert c["zero"] and c["C"] == 0.0 and c["converged"] and min(passed) >= floor, (c, sorted(passed))
    elif truth == 1e9:
        assert c["censored"] and not c["converged"] and len(passed) == 12, c
    else:
        assert c["converged"] and c["C"] <= truth < c["first_fail"] and c["first_fail"] / c["C"] <= 1.05, c

# 2b：兩個 SLO 共用量測時，第二個 SLO 一樣有 12 次可以用（審查 G8：原本合計 12 次，Relaxed 會停在半路）
truth = {"strict": 0.45, "relaxed": 2.0}
runs = {}
for name in truth:
    n_new = 0
    while (r := E.next_rate_slo({k: v[name] for k, v in runs.items()}, 0.32, floor, n_new)) is not None:
        runs[r] = {n: r <= t for n, t in truth.items()}
        n_new += 1
for name, t in truth.items():
    c = E.capacity_from({k: v[name] for k, v in runs.items()}, floor)
    assert c["converged"] and c["C"] <= t < c["first_fail"], (name, c, len(runs))
assert len(runs) > 12, len(runs)

# 3
x, rej = U.solve_admission([[1.0, 2.0], [4.0, 8.0]], [1, 1], [10.0, 0.0])
assert rej[1] == 0.0 and rej[0] > 0, rej

# 4
with tempfile.TemporaryDirectory() as d:
    def cap_file(gpu, cs, converged=True):
        f = Path(d) / f"{gpu}.json"
        f.write_text(json.dumps(dict(gpu=gpu, buckets={str(b): dict(
            classes=[[b, 64, 100]], capacity={"strict": dict(C=c, censored=False, converged=converged)})
            for b, c in zip((256, 768, 1536, 3072), cs)})))
        return str(f)
    plan = fleet_plan.build_from_capacity([cap_file("rtx5060", [4, 3, 2, 0.0]), cap_file("rtx4090", [12, 10, 8, 4])],
                                          "strict", {"rtx5060": 12, "rtx4090": 3})
    assert plan["ratio"]["3072"] == "inf" and plan["order"][0] == 3072 and plan["x"]["rtx4090"]["3072"] == 1.0, plan
    assert plan["bucket_upper"] == [512, 1024, 2048, 10 ** 9]
    try:
        fleet_plan.build_from_capacity([cap_file("rtx5060", [4, 3, 2, 1], converged=False),
                                        cap_file("rtx4090", [12, 10, 8, 4])], "strict", {"rtx5060": 1, "rtx4090": 1})
        raise AssertionError("沒收斂的 C 應該被拒絕")
    except SystemExit:
        pass


# 5：1 張模擬的 5060（--speed 20）、預算很小、到達率遠超過容量 → 每筆到達都要在 CSV 裡（成功或 cancelled）
def gate_regression():
    with tempfile.TemporaryDirectory() as d:
        plan = Path(d) / "plan.json"
        plan.write_text(json.dumps(dict(type_weight={"rtx5060": 1.0}, x={"rtx5060": {"256": 1.0}},
                                        classes=[[256, 64, 1.0]])))
        srv = subprocess.Popen([sys.executable, str(ROOT / "serving/fake_vllm.py"), "--port", "18191", "--speed", "20"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            time.sleep(1.5)
            out = Path(d) / "r_hetero.csv"
            subprocess.run([sys.executable, str(ROOT / "profiling/fleet.py"), "--backend", "rtx5060=http://127.0.0.1:18191",
                            "--plan", str(plan), "--policy", "hetero", "--profile", "rtx5060=11300:640",
                            "--rate", "200", "--duration", "6", "--grace", "2", "--out", str(out)],
                           check=True, stdout=subprocess.DEVNULL)
            meta = json.loads(out.with_name("r_hetero_meta.json").read_text())
            rs = list(csv.DictReader(open(out)))
        finally:
            srv.terminate()
        assert len(rs) == meta["n_requests"] and meta["n_unsent"] == 0, (len(rs), meta["n_requests"], meta["n_unsent"])
        n_cancel = sum(r["error"] == "cancelled" for r in rs)
        assert n_cancel > 0 and meta["hetero_stats"]["gated_requests"] > 0, (n_cancel, meta["hetero_stats"])
        return len(rs), n_cancel


n, nc = gate_regression()
print(f"OK  (D18 的 1e9 與暖機、D19 收斂 / floor / 上限、退回 λ=0、C=0 的 plan、超載的 hetero：{n} 筆到達全部寫入，{nc} 筆 cancelled)")
