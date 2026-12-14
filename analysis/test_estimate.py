#!/usr/bin/env python3
"""estimate.py 的自我檢查：答案已知的合成資料，加上對假 vLLM server 實際跑 sweep.py、loadgen.py。

用法：.venv/bin/python analysis/test_estimate.py   （約 10 秒，全部通過時印 OK）
"""
import asyncio
import csv
import math
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "profiling"))
import estimate as E  # noqa: E402
import loadgen  # noqa: E402
import sweep  # noqa: E402
from test_sweep import FIRST, ITL, start_mock  # noqa: E402


def req(start, e2e, ok=1, i=128, o=64, ttft=0.1, tpot=0.01, lag=0.0, err=""):
    return dict(start_ts=start, e2e_s=e2e if ok else None, ok=ok, in_len=i, out_len=o,
                ttft_s=ttft if ok else None, tpot_s=tpot if ok else None, lag_s=lag, phase="steady", error=err)


def pt(c, n, drain=True):
    """sweep 的一個並發數：steady 在 t=1 送出、t=1.5 完成 n 筆，drain 在 t=2 送出 → X = n。"""
    rs = [dict(req(1.0, 0.5), concurrency=c) for _ in range(n)] + [dict(req(0.0, 0.1), concurrency=c, phase="ramp")]
    return rs + ([dict(req(2.0, 0.5), concurrency=c, phase="drain")] if drain else [])


def fifo(rate, service, duration, servers=1):
    """確定性到達（間隔 1/rate）、固定服務時間、servers 個 FIFO server 的完成時間。"""
    free = [0.0] * servers
    rows = []
    for k in range(int(rate * duration)):
        t = k / rate
        j = min(range(servers), key=free.__getitem__)
        free[j] = max(t, free[j]) + service
        rows.append(req(t, free[j] - t))
    return rows


def synthetic():
    # D1：ν̂ 標成已飽和要有證據
    t = E.nu_hat(pt(1, 10) + pt(4, 20) + pt(16, 20))[(128, 64)]
    assert t["X"] == {1: 10, 4: 20, 16: 20} and t["nu"] == 20 and t["saturated"], t
    assert not E.nu_hat(pt(1, 10) + pt(4, 20) + pt(16, 22, drain=False))[(128, 64)]["saturated"]  # 最大並發數缺值
    assert not E.nu_hat(pt(4, 20))[(128, 64)]["saturated"]  # 只有一個並發數
    assert E.saturated_nu(E.nu_hat(pt(4, 20) + pt(16, 20))) == {(128, 64): 20}
    try:
        E.saturated_nu(E.nu_hat(pt(4, 10) + pt(16, 20)))
        raise AssertionError("未飽和的 ν̂ 應該被拒絕")
    except ValueError:
        pass
    # D17：補量的檔案整個取代同一類別，不跨檔合併並發數
    with tempfile.TemporaryDirectory() as d:
        def save(name, rows):
            f = Path(d) / name
            with open(f, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            return str(f)
        a = save("a.csv", pt(4, 10) + pt(16, 20))       # 未飽和
        b = save("b.csv", pt(16, 30) + pt(64, 30))      # 補量：飽和
        assert E.sweep_nu(f"{a},{b}") == {(128, 64): 30}
        for spec in (a, f"{b},{a}"):  # 只有原本的、或順序反了 → 用的是未飽和那份
            try:
                E.sweep_nu(spec)
                raise AssertionError(spec)
            except ValueError:
                pass

    # D2：第一個不合格的前一格；最小就不合格時沒有值；一直合格時只是下界
    assert E.highest_before_failure({1.0: True, 1.1: True, 1.21: False, 1.331: True}) == (1.1, False)
    assert E.highest_before_failure({1.0: False, 1.1: True}) == (None, False)
    assert E.highest_before_failure({1.0: True, 1.1: True}) == (1.1, True)

    # D3：失敗算不達標；μ̂ 取 min(·, ν̂)；一直合格而且還沒到 ν̂ 時拒絕
    rows = [req(0, 1), req(0, 1, ttft=2.0), req(0, 1, ok=0, err="TimeoutError()"), req(0, 1)]
    assert E.attainment(rows, 1.0, 0.05) == 0.5
    runs = [(1.0, [req(0, 1)]), (1.1, [req(0, 1)]), (1.21, [req(0, 1, ttft=5.0)])]
    assert E.mu_hat(runs, 1, 1, 0.9, nu=5.0) == 1.1 and E.mu_hat(runs, 1, 1, 0.9, nu=1.05) == 1.05
    assert E.mu_hat(runs[:2], 1, 1, 0.9, nu=1.05) == 1.05  # 一直合格，但已經超過 ν̂
    for bad in ([runs[:2], 1, 1, 0.9, 5.0],  # 一直合格、還沒到 ν̂：只是下界
                [[(1.0, [req(0, 1, lag=0.5)]), (1.1, [req(0, 1, ttft=5.0)])], 1, 1, 0.9, 5.0]):  # 無效的結果
        try:
            E.mu_hat(*bad)
            raise AssertionError(f"mu_hat 應該拒絕 {bad}")
        except ValueError:
            pass

    # D12：lag p99 > 0.1 秒、或有不是逾時的失敗 → 無效；逾時的失敗不影響有效性
    assert E.validity([req(0, 1, lag=0.01)] * 99 + [req(0, 1, lag=5.0)])[0]
    assert not E.validity([req(0, 1, lag=0.01)] * 98 + [req(0, 1, lag=5.0)] * 2)[0]
    assert E.validity([req(0, 1), req(0, 1, ok=0, err="TimeoutError()")])[0]
    assert not E.validity([req(0, 1), req(0, 1, ok=0, err="HTTP 500: boom")])[0]

    # D4：負載 0.9 的 FIFO 穩定；負載 1.1 的 FIFO 積壓以 10 − 1/0.11 ≈ 0.909 req/s 成長
    stable, over = fifo(10, 0.09, 600), fifo(10, 0.11, 600)
    assert abs(E.backlog_slope(stable, 0, 600)) < 1e-3 and E.is_stable(stable, 0, 600, 10)
    s = E.backlog_slope(over, 0, 600)
    assert abs(s - (10 - 1 / 0.11)) < 0.01 and not E.is_stable(over, 0, 600, 10), s
    # 失敗的請求算沒完成：一半失敗時積壓以 5 req/s 成長
    half = [dict(r, ok=k % 2) for k, r in enumerate(fifo(10, 0.05, 600, servers=2))]
    assert abs(E.backlog_slope(half, 0, 600) - 5) < 0.05
    assert E.max_stable_rate([(10, stable, 0, 600), (11, over, 0, 600)]) == 10
    try:
        E.max_stable_rate([(10, stable, 0, 600)])  # 一直穩定：只是下界
        raise AssertionError("max_stable_rate 應該拒絕沒有遇到不穩定的掃描")
    except ValueError:
        pass

    # 飽和完成率：每 0.5 秒完成一筆、類別 1:3 交錯 → 2 req/s、q̂ = 0.25 / 0.75
    rows = [req(t * 0.5, 0.0, i=128 if t % 4 == 0 else 3072) for t in range(600)]
    rate, q = E.saturated_rate(rows, 0.0)
    assert rate == 2.0 and q == {(128, 64): 0.25, (3072, 64): 0.75}, (rate, q)

    # P1：blocks=100、bs=16、(512, 64) 每筆 36 塊 → c=2 不飽和、c=4 飽和；邊界在 c=2 與 c=4 之間
    def pts(obs):
        return [dict(in_len=512, out_len=64, concurrency=c, preemptions=float(s), running_max=float(c))
                for c, s in zip((1, 2, 4, 8), obs)]
    r = E.p1(pts([0, 0, 1, 1]), 100, 16)
    assert r["accuracy"] == 1 and r["passed"], r
    r = E.p1(pts([0, 1, 1, 1]), 100, 16)  # c=2 判錯，緊鄰邊界
    assert r["accuracy"] == 0.75 and r["misses_near_boundary"] and not r["passed"]  # 75% < 90%
    r = E.p1(pts([1, 0, 1, 1]), 100, 16)  # c=1 判錯，離邊界兩格
    assert not r["misses_near_boundary"]
    big = pts([0, 0, 1, 1]) + [dict(p, in_len=128, preemptions=0.0) for p in pts([0] * 4)]
    r = E.p1(big, 100, 16)  # (128, 64) 每筆 12 塊，c=8 → 96 ≤ 100 不飽和
    assert r["accuracy"] == 1 and r["baseline_accuracy"] == 0.75 and r["distinguishable"], r
    r = E.p1([dict(p, running_max=p["concurrency"] - 1.0) if p["concurrency"] == 4 else p
              for p in pts([0, 0, 0, 1])], 100, 16)  # running_max < c 也算觀測到飽和
    assert r["accuracy"] == 1
    assert E.p1(pts([0, 0, 1, 1]), 100, 16, max_num_seqs=4)["n"] == 3
    assert E.p1(pts([0, 0, 0, 0]), 100, 16)["baseline_accuracy"] == 1  # c0 = ∞：全部預測不飽和

    # P2：4090 / 5060 的比值隨輸入長度從 2 漲到 3 → 通過；倒過來 → 不通過
    mix = {(128, 64): 3, (128, 256): 1, (3072, 64): 1}
    small = {c: 1.0 for c in mix}
    big = {(128, 64): 2.0, (128, 256): 2.0, (3072, 64): 3.0}
    r = E.p2(small, big, mix)
    assert r["r"] == [2.0, 3.0] and r["passed"], r
    assert not E.p2(big, small, mix)["passed"]
    # 合併：同一個輸入格點的輸出依 q_{o|i} 調和平均（推論 1）
    big2 = {**big, (128, 256): 1.0}
    assert abs(E.p2(small, big2, mix)["r"][0] - 1 / (0.75 / 2 + 0.25 / 1)) < 1e-12
    # fractions：toy 例子（docs/router.md 第 6 節）→ Λ_thr = 48；5060 型全拿短的、長的 1/4，4090 型拿長的 3/4
    nus = {"5060": {(128, 64): 4.0, (3072, 64): 1.0}, "4090": {(128, 64): 8.0, (3072, 64): 6.0}}
    r = E.fractions(nus, {"5060": 12, "4090": 3}, {(128, 64): 1, (3072, 64): 1})
    kw = r["request_router_kwargs"]
    assert set(kw) == {"fractions", "in_grid"} and kw["in_grid"] == [128, 3072]  # = HeteroRouter.initialize_state 的參數
    assert abs(r["lam_thr"] - 48) < 1e-6 and abs(r["lam_rr"] - 24) < 1e-9 and r["distinct_vs_p2c"], r
    f = kw["fractions"]
    assert all(abs(a - b) < 1e-6 for a, b in zip(f["5060"] + f["4090"], [1, 0.25, 0, 0.75])), f
    # 同一個輸入格點的兩個輸出合併成一格；知道輸出長度時的門檻不會比較低（命題 R3）
    nus2 = {g: {**v, (128, 1024): v[(128, 64)] / 4} for g, v in nus.items()}
    nus2["4090"][(128, 1024)] = 8.0
    r2 = E.fractions(nus2, {"5060": 12, "4090": 3}, {(128, 64): 1, (128, 1024): 1, (3072, 64): 2})
    assert r2["request_router_kwargs"]["in_grid"] == [128, 3072] and r2["lam_thr_known_out"] >= r2["lam_thr"] - 1e-9
    assert r2["lam_thr_known_out"] > 1.01 * r2["lam_thr"], r2  # 這個例子裡知道輸出長度有幫助
    try:
        E.fractions(nus, {"5060": 12, "4090": 3}, {(128, 1024): 1})
        raise AssertionError("缺類別要拒絕")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.csv"
        f.write_text("TIMESTAMP,ContextTokens,GeneratedTokens\nx,200,100\nx,300,700\nx,9000,1\nx,200,150\n")
        # 線性距離最近（D6）：300→128、150→64；用 log 尺度的話會是 512、256
        assert E.trace_mix(f, [128, 512, 3072], [64, 256, 1024]) == {(128, 64): 2, (128, 1024): 1, (3072, 64): 1}
    # P3
    r = E.p3(1 / (0.5 / 4 + 0.5 / 1), {(3072, 64): 0.5, (128, 1024): 0.5}, {(3072, 64): 4.0, (128, 1024): 1.0})
    assert abs(r["ratio"] - 1) < 1e-12 and r["passed"] and r["excludes_arithmetic_mean"]
    # C1
    rows = [req(0, 1, i=128)] * 9 + [req(0, 1, i=128, ok=0)] + [req(0, 1, i=3072)] * 10
    both = [(128, 64), (3072, 64)]
    assert E.c1(rows, 1, 1, 0.9, both)["static_usable"] and not E.c1(rows, 1, 1, 0.96, both)["static_usable"]
    assert not E.c1(rows, 1, 1, 0.9, both + [(512, 64)])["static_usable"]  # 沒出現的類別（D16）

    # P4、P8：一個類別，5060 = 1 req/s，4090 = 3 req/s → Λ_RR = 15、Λ_pool = 21；切片 = 1 req/s 時 G = 21/15
    cap = [[1.0], [3.0]]
    r = E.p4(16.0, cap, [12, 3], [1.0])
    assert abs(r["lam_rr"] - 15) < 1e-9 and abs(r["lam_pool"] - 21) < 1e-9 and r["passed"] and r["distinguishable"]
    assert not E.p4(18.0, cap, [12, 3], [1.0])["passed"]
    assert E.p4(17, [[1.0]], [20], [1.0])["passed"]  # 剛好 −15% 算通過（跟 P4b、P8a 一致）
    # P4b 以引理 R4 的上界為準：12 張 5060 的 pool = 12，/ (132/210) = 19.09（< Λ_pool = 21）
    assert abs(E.p4b(19.0, cap, [12, 3], [1.0])["lam_p2c"] - 12 * 210 / 132) < 1e-9
    assert E.p4b(17.0, cap, [12, 3], [1.0])["passed"] and E.p4b(20.0, cap, [12, 3], [1.0])["passed"]
    assert not E.p4b(16.0, cap, [12, 3], [1.0])["passed"] and not E.p4b(20.5, cap, [12, 3], [1.0])["passed"]
    g = E.gain_g([1.0], [3.0], [1.0], [1.0])
    assert abs(g - 1.4) < 1e-12
    r = E.p8(21.0, 15.0, 21.0, 21.0, g)
    assert r["p8a_passed"] and r["p8a_distinguishable"] and r["p8b_passed"]
    assert E.p8(1.12 * g, 1.0, 1, 1, g)["p8a_passed"] and not E.p8(1.16 * g, 1.0, 1, 1, g)["p8a_passed"]  # ±15% 是相對 G
    assert not E.p8(1, 1, 1.06, 1.0, g)["p8b_passed"]
    assert E.p8(1, 1, 1, 1, 0.6)["p8a_distinguishable"] and not E.p8(1, 1, 1, 1, 1.0)["p8a_distinguishable"]  # D15
    assert abs(E.DISTINCT - 1.15 / 0.85) < 1e-12 and round(E.DISTINCT, 3) == 1.353

    # P5：跟第 7.3 節的寫法（先由整張卡反推 O）逐項算一次，W 任意
    M, b, util, W = 24564 * 2 ** 20, 28672, 0.85, 3.1e9
    kw = 610_000
    O = util * M - W - kw * b
    lit = kw - 2 * (W + O) / b
    r = E.p5(kw, [lit / 3] * 3, M, b, util)
    assert abs(r["predicted"] - lit) < 1e-6 and r["passed"] and r["distinguishable"], r
    assert not E.p5(kw, [kw / 3] * 3, M, b, util)["passed"]  # 依比例切分
    r = E.p5(kw, [lit / 3] * 3, M, b, util, slice_mem_bytes=[M / 3] * 3)
    assert abs(r["predicted_with_slice_mem"] - r["predicted"]) < 1e-6  # 切片加起來 = M 時兩者相同
    r = E.p5(kw, [lit / 3] * 3, M, b, util, slice_mem_bytes=[0.33 * M] * 3)
    assert abs(r["predicted"] - r["predicted_with_slice_mem"] - util * 0.01 * M / b) < 1e-6

    # P6、P7
    r = E.p6({(128, 1024): 0.6, (3072, 64): 0.9}, {(128, 1024): 1.0, (3072, 64): 1.0})
    assert r["passed"] and not r["a4_violated"]
    assert E.p6({(128, 1024): 1.1, (3072, 64): 1.3}, {(128, 1024): 1.0, (3072, 64): 1.0})["a4_violated"]
    tp = lambda v: [dict(req(0, 1, o=512, tpot=v), concurrency=1),  # noqa: E731
                    dict(req(0, 1, o=512, tpot=99.0), concurrency=1, phase="ramp"),
                    dict(req(0, 1, o=64, tpot=99.0), concurrency=1), dict(req(0, 1, o=512, tpot=99.0), concurrency=4)]
    assert E.p7(tp(0.010), tp(0.020), tp(0.012), tp(0.013))["passed"]
    assert not E.p7(tp(0.010), tp(0.020), tp(0.009), tp(0.010))["passed"]  # capped 沒有比 free 慢


def result_files():
    """p6 / p7 的命令列：從結果檔（CSV 或結果目錄）算，類別取自資料，K 片 t0 相差太多時標記。"""
    fields = ["start_ts", "e2e_s", "ok", "in_len", "out_len", "ttft_s", "tpot_s", "lag_s", "phase", "error", "concurrency"]

    def write(d, name, rows, t0):
        run = Path(d) / name
        run.mkdir()
        with open(run / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(dict(r, concurrency=r.get("concurrency", 0)) for r in rows)
        (run / f"{name}_metrics.csv").write_text("t\n")  # 目錄裡的其他 CSV 不算
        (run / f"{name}_meta.json").write_text(f'{{"t0_epoch": {t0}}}')
        return run

    def saturated(rate, cls, t0):  # 在 [t0+60, t0+240) 每秒完成 rate 筆
        i, o = cls
        return [req(t0 + 60 + k / rate, 0.0, i=i, o=o) for k in range(int(180 * rate))]

    D, P = (128, 1024), (3072, 64)
    with tempfile.TemporaryDirectory() as d:
        wd = write(d, "wd", saturated(10, D, 0), 0)
        wp = write(d, "wp", saturated(10, P, 0), 0)
        dec = [write(d, f"d{k}", saturated(2.5, D, 3 * k), 3 * k) for k in range(3)]  # t0 相差 6 秒
        pre = [write(d, f"p{k}", saturated(3, P, 0), 0) for k in range(3)]
        r = E.p6_runs(wd, str(wp / "wp.csv"), dec, pre)
        assert abs(r["ratio_decode"] - 0.75) < 1e-9 and abs(r["ratio_prefill"] - 0.9) < 1e-9 and r["passed"], r
        assert r["decode"]["spread_ok"] and abs(r["decode"]["t0_spread_s"] - 6) < 1e-9
        late = [write(d, "late", saturated(2.5, D, 20), 20)]
        assert not E.p6_runs(wd, wp, dec[:2] + late, pre)["decode"]["spread_ok"]
        try:
            E.p6_runs(wd, wp, pre, dec)  # 類別對不上要拒絕
            raise AssertionError("mismatched classes accepted")
        except ValueError:
            pass
        E.main(["p6", "--whole", str(wd), str(wp), "--decode", *map(str, dec), "--prefill", *map(str, pre)])

        tp = lambda v: [dict(req(0, 1, o=512, tpot=v), concurrency=1)] * 5  # noqa: E731
        runs = [write(d, n, tp(v), 0) for n, v in (("fa", 0.010), ("fl", 0.020), ("ca", 0.012), ("cl", 0.013))]
        r = E.p7_runs(*runs)
        assert r["passed"] and abs(r["tpot_p50_s"]["free_loaded"] - 0.020) < 1e-12, r
        E.main(["p7", *map(str, runs)])


async def end_to_end():
    runner, port = await start_mock()
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "s.csv"
        await sweep.main(["--url", url, "--gpu", "mock", "--in-lens", "16", "--out-lens", "5",
                          "--concurrency", "1,4", "--requests-per-point", "1", "--rounds", "4",
                          "--metrics-interval", "0.05", "--out", str(out)])
        nu = E.nu_hat(E.load_rows(out))[(16, 5)]
        out2 = Path(d) / "p.csv"
        await loadgen.main(["--url", url, "--gpu", "mock", "--rate", "20", "--classes", "8:2,16:3",
                            "--duration", "2", "--out", str(out2)])
        rows, meta = E.load_rows(out2), E.load_meta(out2)
        E.main(["run", str(out2), "--ttft", "1", "--tpot", "1", "--alpha", "0.9"])
        E.main(["nu", str(out)])
    await runner.cleanup()

    # 假 server 沒有排隊：每筆 S = FIRST + 4·ITL，c 個 worker 的 throughput = c / S
    s = FIRST + 4 * ITL
    for c in (1, 4):
        assert abs(nu["X"][c] * s / c - 1) < 0.1, (c, nu["X"][c])
    assert nu["nu"] == nu["X"][4] and not nu["saturated"]  # 線性成長 → 標記未飽和
    # loadgen 的 t0_epoch：start_ts ≈ t0 + sched_s + lag_s
    assert max(abs(r["start_ts"] - meta["t0_epoch"] - r["sched_s"] - r["lag_s"]) for r in rows) < 0.01
    assert E.attainment(rows, 1, 1) == 1.0 and E.validity(rows)[0]


random.seed(0)
synthetic()
result_files()
asyncio.run(end_to_end())
print("OK")
