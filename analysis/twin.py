#!/usr/bin/env python3
"""校準過的 vLLM 步進模型（docs/twin.md）：serving/fake_vllm.py 的 Engine 在虛擬時間裡跑。

一步的時間 d = θ·f，f = (1, prefill token 數, decode 請求數, decode 的 context 總長)，θ = (c0, cp, cd, ca)；
client 端多 o 秒（去回各一半）。每筆請求記下累積特徵 G 的差，所以 TTFT − o 與 TPOT 都是 θ 的線性函數（校準用）。

用法：
  python analysis/twin.py calibrate             # 用 11/24 的掃描校準兩種卡 → results/twin/params.json（T1）
  python analysis/twin.py heldout               # T2：11/25 的高並發掃描
  python analysis/twin.py replay                # T3：逐筆回放 12/03 的多卡結果，用 fleet_report 判定
  python analysis/twin.py capacity              # T4：照 capacity.py 的搜尋算 C_twin → results/twin/capacity.json
  python analysis/twin.py selfcheck             # 程式本身的檢查（docs/twin.md 第 3 節最後）
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import heapq
import io
import json
import math
import random
import shutil
import statistics as st
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "serving"), str(ROOT / "profiling"), str(ROOT / "analysis")]
import estimate as E  # noqa: E402
from fake_vllm import Engine  # noqa: E402
from loadgen import poisson  # noqa: E402

KV = {"rtx5060": 82944, "rtx4090": 595520}  # cache_config_info 的 kv_cache_size_tokens（11/24 的 meta）
PROF = ROOT / "results/profiling"
DEV = {"rtx5060": PROF / "20261124t130112z-sweep-rtx5060/profile_rtx5060.csv",
       "rtx4090": PROF / "20261124t175624z-sweep-rtx4090/profile_rtx4090.csv"}
HELD = {"rtx5060": PROF / "20261125t120748z-sweep-rtx5060/profile_rtx5060.csv",
        "rtx4090": PROF / "20261125t120618z-sweep-rtx4090/profile_rtx4090.csv"}
FLEET = ROOT / "results/fleet/20261203t063125z-fleet"
TRACE = ROOT / "data/AzureLLMInferenceTrace_conv.csv"
OUT = ROOT / "results/twin"
THETA0 = (0.009, 0.000085, 0.00003, 0.0)  # fake_vllm 的預設值（5060 c=1 估的）；o0 = 0
SLOS = (("strict", 0.5, 0.05), ("relaxed", 1.5, 0.1))
# capacity.py 的 --start = 0.7 × 第一次算出的 Strict C_twin（docs/twin.md 第 5 節；docs/status.md 的叢集指令用同一組，
# 所以叢集與 twin 的速率格點一樣）。第一次用的是 docs/status.md 原本的猜測 256=4,768=2,1536=1.5,3072=0.5 / 12,6,4,2。
START = {"rtx5060": {256: 16, 768: 5.5, 1536: 2.2, 3072: 0.32},
         "rtx4090": {256: 78, 768: 23, 1536: 11, 3072: 6.9}}


def make_engine(gpu: str) -> Engine:
    return Engine(SimpleNamespace(kv_tokens=KV[gpu], block_size=16, max_num_seqs=256, max_num_batched_tokens=2048))


def simulate(gpu, theta, o, arrivals=(), closed=None, horizon=math.inf) -> list[dict]:
    """arrivals：[(送出時間, 輸入, 輸出, tag)]（open loop）；closed：(c, n, 輸入, 輸出)，照 profiling/sweep.py 的閉迴路，tag = 序號。
    回傳每筆 dict(tag, t_send, ok, ttft, tpot, e2e, n, Ft, Fp)；Ft、Fp 是 5 維（θ 的 4 個 + o 的係數）。
    horizon（client 時間）之前沒做完的記 ok=0。"""
    eng, th = make_engine(gpu), tuple(theta)
    heap, k = [], 0

    def send(t_send, i, out, tag):
        nonlocal k
        heapq.heappush(heap, (t_send + o / 2, k, i, out, tag, t_send))
        k += 1

    nxt = 0
    if closed:
        c, n, i_c, o_c = closed
        for j in range(c):
            send(0.0, i_c, o_c, j)
        nxt = c
    for a in arrivals:
        send(*a)
    t, G = 0.0, [0.0, 0.0, 0.0, 0.0]
    rec, done = {}, []

    def admit(x, garr):
        t_enter, _, i, out, tag, t_send = x
        s = eng.submit(i, out)
        rec[s.rid] = dict(tag=tag, t_send=t_send, enter=t_enter, n=out, Garr=garr)

    while True:
        if not eng.running and not eng.waiting:
            if not heap:
                break
            t = max(t, heap[0][0])
            while heap and heap[0][0] <= t:
                admit(heapq.heappop(heap), list(G))
        if t - o / 2 > horizon:
            break
        grant = eng.step_plan()
        if not grant:
            raise RuntimeError(f"{gpu}: 引擎卡住（KV 被進行中的 prefill 佔滿）t={t:.1f}")
        f = eng.features(grant)
        d = th[0] + th[1] * f[1] + th[2] * f[2] + th[3] * f[3]
        te = t + d
        while heap and heap[0][0] < te:  # 這一步中間到的：下一步才能進場，這一步剩下的算進它的 TTFT
            x = heapq.heappop(heap)
            fr = (x[0] - t) / d
            admit(x, [G[j] + f[j] * fr for j in range(4)])
        G = [G[j] + f[j] for j in range(4)]
        t = te
        for s, fin in eng.apply(grant):
            r = rec[s.rid]
            if s.out == 1:
                r["first"], r["Gf"] = t, G
            if fin:
                r["last"], r["Gl"] = t, G
                done.append(rec.pop(s.rid))
                if closed and nxt < closed[1]:
                    send(t + o / 2, closed[2], closed[3], nxt)
                    nxt += 1
    out = []
    for r in done:
        n = r["n"]
        ttft, e2e = r["first"] - r["enter"] + o, r["last"] - r["enter"] + o
        ok = r["t_send"] + e2e <= horizon
        out.append(dict(tag=r["tag"], t_send=r["t_send"], ok=ok, ttft=ttft, e2e=e2e, n=n,
                        tpot=(r["last"] - r["first"]) / (n - 1) if n > 1 else 0.0,
                        Ft=[r["Gf"][j] - r["Garr"][j] for j in range(4)] + [1.0],
                        Fp=[(r["Gl"][j] - r["Gf"][j]) / max(n - 1, 1) for j in range(4)] + [0.0]))
    for r in list(rec.values()) + [dict(tag=x[4], t_send=x[5], n=x[3]) for x in heap]:  # 沒做完的
        out.append(dict(tag=r["tag"], t_send=r["t_send"], ok=False, ttft=math.inf, e2e=math.inf, n=r["n"],
                        tpot=math.inf, Ft=None, Fp=None))
    return out


# ---------- 掃描資料（閉迴路） ----------

def sweep_points(path) -> dict[tuple[int, int, int], tuple[float, float]]:
    """{(輸入, 輸出, 並發): (steady 的 TTFT 中位數, TPOT 中位數)}，只用成功的請求。"""
    acc = defaultdict(lambda: ([], []))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["ok"] == "1" and r["phase"] == "steady":
                a = acc[(int(r["in_len"]), int(r["out_len"]), int(r["concurrency"]))]
                a[0].append(float(r["ttft_s"]))
                a[1].append(float(r["tpot_s"]))
    return {k: (st.median(v[0]), st.median(v[1])) for k, v in acc.items()}


def sim_point(args) -> dict:
    """一個掃描點：模擬中位數，以及中位數附近（40–60 百分位）請求的平均特徵（校準用的一列）。"""
    gpu, theta, o, (i, out, c) = args
    n = max(32, 8 * c)
    rows = simulate(gpu, theta, o, closed=(c, n, i, out))
    steady = [r for r in rows if c <= r["tag"] < n - c] or rows

    def band(key, F):
        rs = sorted(steady, key=lambda r: r[key])
        lo, hi = int(0.4 * len(rs)), max(int(0.6 * len(rs)), int(0.4 * len(rs)) + 1)
        return np.mean([r[F] for r in rs[lo:hi]], axis=0)

    tt = sorted(r["ttft"] for r in steady)
    return dict(ttft=st.median(tt), tpot=st.median(r["tpot"] for r in steady), Ft=band("ttft", "Ft"), Fp=band("tpot", "Fp"),
                spread=tt[int(0.9 * (len(tt) - 1))] / tt[int(0.1 * (len(tt) - 1))])


def run_points(gpu, theta, o, keys, pool) -> dict:
    return dict(zip(keys, pool.map(sim_point, [(gpu, tuple(theta), o, k) for k in keys])))


def stalled_points(path) -> set:
    """docs/twin.md 第 2 節第二次修訂的規則 1（修正後）：ramp 的 TTFT 有 > 5 秒的、也有 < 1 秒的、中間（1–5 秒）一個都沒有
    （DNS 逾時是兩群；真的排隊是連續分佈），而且 steady 的 TTFT 中位數 < 1 秒。"""
    ramp, steady = defaultdict(list), defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["ok"] == "1":
                k = (int(r["in_len"]), int(r["out_len"]), int(r["concurrency"]))
                (ramp if r["phase"] == "ramp" else steady if r["phase"] == "steady" else defaultdict(list))[k].append(float(r["ttft_s"]))
    return {k for k, v in ramp.items() if max(v) > 5 and min(v) < 1 and not any(1 <= x <= 5 for x in v)
            and steady.get(k) and st.median(steady[k]) < 1}


def calibrate(gpu, pool, iters=20, tol=0.01) -> dict:
    meas = sweep_points(DEV[gpu])
    drop = stalled_points(DEV[gpu])
    keys = sorted(k for k in meas if k not in drop)
    print(f"  [{gpu}] 排除 ramp 卡住的點（規則 1）：{sorted(drop)}", flush=True)
    x = np.array([*THETA0, 0.0])
    hist = []
    for it in range(iters):
        sims = run_points(gpu, x[:4], x[4], keys, pool)
        locked = [k for k in keys if k[2] > 1 and sims[k]["spread"] < 1.02]  # 規則 2：相位鎖定的點不用 TTFT 列
        A = np.array([sims[k]["Ft"] / meas[k][0] for k in keys if k not in locked]
                     + [sims[k]["Fp"] / meas[k][1] for k in keys])
        scale = np.abs(A).max(axis=0)
        scale[scale == 0] = 1
        z, _ = nnls(A / scale, np.ones(len(A)))
        x_new = z / scale
        change = np.max(np.abs(x_new - x) / np.maximum(np.abs(x_new), 1e-12))
        hist.append(dict(iter=it, theta=x_new.tolist(), max_rel_change=float(change), n_locked=len(locked)))
        print(f"  [{gpu}] 第 {it} 次：c0={x_new[0] * 1e3:.3f}ms cp={x_new[1] * 1e6:.2f}us/tok "
              f"cd={x_new[2] * 1e6:.1f}us/seq ca={x_new[3] * 1e9:.1f}ns/tok o={x_new[4] * 1e3:.1f}ms  變化 {change:.3%}"
              f"（相位鎖定 {len(locked)} 點）",
              flush=True)
        x = x_new
        if change < tol:
            break
    return dict(theta=x[:4].tolist(), o=float(x[4]), converged=bool(hist[-1]["max_rel_change"] < tol), history=hist,
                excluded=[list(k) for k in sorted(drop)])


def errors(gpu, params, meas, pool) -> list[dict]:
    keys = sorted(meas)
    sims = run_points(gpu, params["theta"], params["o"], keys, pool)
    return [dict(key=k, meas_ttft=meas[k][0], meas_tpot=meas[k][1], sim_ttft=sims[k]["ttft"], sim_tpot=sims[k]["tpot"],
                 s_ttft=math.log(sims[k]["ttft"] / meas[k][0]), s_tpot=math.log(sims[k]["tpot"] / meas[k][1]),
                 e_ttft=abs(math.log(sims[k]["ttft"] / meas[k][0])), e_tpot=abs(math.log(sims[k]["tpot"] / meas[k][1])))
            for k in keys]


def summarize(errs, label):
    for c in sorted({e["key"][2] for e in errs}) + [None]:
        es = [e for e in errs if c is None or e["key"][2] == c]
        q = lambda v, p: float(np.percentile(v, p))  # noqa: E731
        t, p = [e["e_ttft"] for e in es], [e["e_tpot"] for e in es]
        bt, bp = np.mean([e["s_ttft"] for e in es]), np.mean([e["s_tpot"] for e in es])  # 審查 G9：有正負號的平均
        print(f"  {label} c={'全部' if c is None else c:>4}（{len(es)} 點） TTFT 誤差 中位數 ×{math.exp(q(t, 50)):.2f}、"
              f"90% ×{math.exp(q(t, 90)):.2f}、偏差 {bt:+.2f}；TPOT 中位數 ×{math.exp(q(p, 50)):.2f}、90% ×{math.exp(q(p, 90)):.2f}、"
              f"偏差 {bp:+.2f}（ln 模擬/實測）")


def load_params() -> dict:
    return json.loads((OUT / "params.json").read_text())


def physical_check(gpu, p) -> str:
    """docs/twin.md 第 1 節：ca 在頻寬估計的 0.3–3 倍、c0 ≥ 0.8 × 權重讀取時間。"""
    bw = {"rtx5060": 448e9, "rtx4090": 1008e9}[gpu]
    ca_exp, c0_min = 28672 / bw, 3.09e9 / bw
    c0, ca = p["theta"][0], p["theta"][3]
    ok = 0.3 <= ca / ca_exp <= 3 and c0 >= 0.8 * c0_min
    names = ("c0", "cp", "cd", "ca")
    bound = [n for n, v in zip(names, p["theta"]) if v == 0] + (["o"] if p["o"] == 0 else [])
    return (f"ca = {ca * 1e9:.1f} ns/token（頻寬估計 {ca_exp * 1e9:.1f}，比值 {ca / ca_exp:.2f}）；"
            f"c0 = {c0 * 1e3:.2f} ms（權重讀取 {c0_min * 1e3:.2f} ms）→ {'通過' if ok else '不通過'}"
            + (f"；卡在 0 的參數：{', '.join(bound)}" if bound else ""))


def cmd_calibrate(pool):
    OUT.mkdir(parents=True, exist_ok=True)
    params = {}
    for gpu in DEV:
        params[gpu] = calibrate(gpu, pool)
        print(f"[{gpu}] 合理性檢查：{physical_check(gpu, params[gpu])}")
    ca = {g: params[g]["theta"][3] for g in params}
    print(f"ca 5060 / 4090 = {ca['rtx5060'] / ca['rtx4090']:.2f}（頻寬比 2.25；審查 G5 加的描述性檢查）")
    (OUT / "params.json").write_text(json.dumps(params, indent=1))
    print("T1（開發資料；閉迴路模擬，跟第 3 節寫定的一樣）：")
    for gpu in DEV:
        summarize(errors(gpu, params[gpu], sweep_points(DEV[gpu]), pool), gpu)


def cmd_heldout(pool):
    params = load_params()
    res = {}
    for gpu in HELD:
        meas = sweep_points(HELD[gpu])
        meas = {k: v for k, v in meas.items() if k[2] >= 128}
        errs = errors(gpu, params[gpu], meas, pool)
        dev = sweep_points(DEV[gpu])
        base = [dict(e_ttft=abs(math.log(dev[(i, o, 1)][0] / e["meas_ttft"])), e_tpot=abs(math.log(dev[(i, o, 1)][1] / e["meas_tpot"])))
                for e in errs for i, o, _ in [e["key"]]]
        for e in errs:  # 審查 G1 的飽和基準：11/24 的 c=128 實測 × c/128（TTFT）、× min(c,256)/128（TPOT）
            i, o, c = e["key"]
            e["sat_ttft"] = abs(math.log(dev[(i, o, 128)][0] * c / 128 / e["meas_ttft"]))
            e["sat_tpot"] = abs(math.log(dev[(i, o, 128)][1] * min(c, 256) / 128 / e["meas_tpot"]))
        summarize(errs, gpu)
        res[gpu] = (errs, base)
    for part, cs in (("c=128（跟開發資料同條件：重測一致性，審查 W2）", (128,)), ("c=256、512（真正外插）", (256, 512))):
        es = [e for g in res for e in res[g][0] if e["key"][2] in cs]
        med = lambda k: math.exp(float(np.median([e[k] for e in es])))  # noqa: E731
        print(f"  {part}（{len(es)} 點）：twin TTFT ×{med('e_ttft'):.2f}、TPOT ×{med('e_tpot'):.2f}；"
              f"飽和基準 TTFT ×{med('sat_ttft'):.2f}、TPOT ×{med('sat_tpot'):.2f}")
    allt = [e["e_ttft"] for g in res for e in res[g][0]]
    allp = [e["e_tpot"] for g in res for e in res[g][0]]
    bt = [b["e_ttft"] for g in res for b in res[g][1]]
    bp = [b["e_tpot"] for g in res for b in res[g][1]]
    mt, mp, mbt, mbp = (float(np.median(v)) for v in (allt, allp, bt, bp))
    print(f"T2（{len(allt)} 點）：TTFT 誤差中位數 ×{math.exp(mt):.2f}（門檻 ×1.5）、TPOT ×{math.exp(mp):.2f}（門檻 ×1.25）；"
          f"c=1 預測器 TTFT ×{math.exp(mbt):.2f}、TPOT ×{math.exp(mbp):.2f}")
    nontrivial = mbt > 2 * mt and mbp > 2 * mp
    passed = mt <= math.log(1.5) and mp <= math.log(1.25)
    print(f"T2 → {'通過' if passed else '不通過'}" + ("" if nontrivial else "（對照沒有差兩倍以上：只當描述性）"))
    for gpu in res:
        for e in res[gpu][0]:
            print(f"    {gpu} {e['key']}: TTFT 實測 {e['meas_ttft']:.3f}s 模擬 {e['sim_ttft']:.3f}s；"
                  f"TPOT 實測 {e['meas_tpot'] * 1e3:.1f}ms 模擬 {e['sim_tpot'] * 1e3:.1f}ms")


# ---------- T3：12/03 多卡結果的逐筆回放 ----------

FLEET_COLS = ["policy", "rate", "req_idx", "sched_s", "lag_s", "in_len", "out_len", "backend", "gpu_type", "ok",
              "ttft_s", "tpot_s", "e2e_s", "out_tokens", "start_ts", "error"]


def replay_file(args):
    src, dst, params = args
    meta = json.loads(src.with_name(src.stem + "_meta.json").read_text())
    rows = list(csv.DictReader(open(src)))
    by_b = defaultdict(list)
    for r in rows:
        by_b[r["backend"]].append(r)
    horizon = meta["duration"] + meta["grace"]
    out = []
    for b, rs in by_b.items():
        gpu = rs[0]["gpu_type"]
        if gpu not in params:  # 在閘門等的（gpu_type = gate）：12/03 沒有
            raise SystemExit(f"{src.name}: 未知的卡型 {gpu}")
        p = params[gpu]
        sims = simulate(gpu, p["theta"], p["o"], [(float(r["sched_s"]), int(r["in_len"]), int(r["out_len"]), j)
                                                  for j, r in enumerate(rs)], horizon=horizon)
        for s in sims:
            r = rs[s["tag"]]
            out.append({**{k: r[k] for k in ("policy", "rate", "req_idx", "sched_s", "in_len", "out_len", "backend", "gpu_type")},
                        "lag_s": 0, "ok": int(s["ok"]), "ttft_s": s["ttft"] if s["ok"] else "",
                        "tpot_s": s["tpot"] if s["ok"] else "", "e2e_s": s["e2e"] if s["ok"] else "",
                        "out_tokens": s["n"] if s["ok"] else "", "start_ts": meta["t0_epoch"] + float(r["sched_s"]),
                        "error": "" if s["ok"] else "cancelled"})
    out.sort(key=lambda r: int(r["req_idx"]))
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FLEET_COLS)
        w.writeheader()
        w.writerows(out)
    shutil.copy(src.with_name(src.stem + "_meta.json"), dst.with_name(dst.stem + "_meta.json"))
    return dst.name


def verdicts(run_dir: Path, hm: str) -> dict:
    """用 analysis/fleet_report.py（同一支判定程式）算每個 (策略, 速率) 是否合格與每個策略的 goodput 速率。"""
    import fleet_report
    with contextlib.redirect_stdout(io.StringIO()):
        fleet_report.main([str(run_dir), "--hackmd", hm])
    rows = list(csv.DictReader(open(run_dir / "summary.csv")))
    v = {(r["policy"], float(r["rate"])): int(r["slo_pass"]) for r in rows}
    good = {}
    for pol in sorted({p for p, _ in v}):
        best = None
        for rate in sorted(r for p, r in v if p == pol):
            if not v[(pol, rate)]:
                break
            best = rate
        good[pol] = best
    return dict(passed=v, goodput=good, summary=rows)


def cmd_replay(pool, params=None, label="twin", scale=1.0):
    params = params or load_params()
    if scale != 1.0:  # 審查 G2 的敏感度：每一步的時間乘上 scale
        params = {g: dict(theta=[v * scale for v in p["theta"]], o=p["o"]) for g, p in params.items()}
        label = f"{label}_x{scale:g}"
    srcs = [f for f in sorted(FLEET.glob("r*_*.csv")) if not f.stem.endswith("_metrics")]
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        real, sim = Path(tmp) / "real", OUT / f"replay_1203_{label}"
        real.mkdir()
        sim.mkdir(parents=True, exist_ok=True)
        for f in srcs:  # 實測：複製一份再判定（不改 results/fleet 裡 commit 過的 summary.csv）
            shutil.copy(f, real / f.name)
            shutil.copy(f.with_name(f.stem + "_meta.json"), real / (f.stem + "_meta.json"))
        list(pool.map(replay_file, [(f, sim / f.name, params) for f in srcs]))
        for name, hm in (("strict", "0.5,0.05"), ("relaxed", "1.5,0.1")):
            res[name] = (verdicts(real, hm), verdicts(sim, hm))
    agree = total = exact = near = 0
    grid = sorted({r for v in res.values() for (_, r) in v[0]["passed"]})
    print(f"T3（{label}）：12/03 回放，判定用 analysis/fleet_report.py --hackmd")
    for name, (rv, sv) in res.items():
        for key, p in sorted(rv["passed"].items()):
            total += 1
            agree += p == sv["passed"][key]
        for pol in sorted(rv["goodput"]):
            a, b = rv["goodput"][pol], sv["goodput"][pol]
            ia = -1 if a is None else grid.index(a)
            ib = -1 if b is None else grid.index(b)
            exact += ia == ib
            near += abs(ia - ib) <= 1
            print(f"  {name:7s} {pol:9s} goodput 實測 {a}、模擬 {b}")
        print(f"  {name:7s} " + "  ".join(f"{p}@{r:g}:{rv['passed'][(p, r)]}{sv['passed'][(p, r)]}"
                                         for p, r in sorted(rv["passed"])) + "（實測、模擬）")
    real_all = [p for v in res.values() for p in v[0]["passed"].values()]
    print(f"  判定一致 {agree}/{total} = {agree / total:.0%}（門檻 85%）；goodput 相同 {exact}/8（門檻 6）、差一格以內 {near}/8（門檻 8）")
    print(f"  對照：全部判合格 {sum(real_all) / total:.0%}、全部判不合格 {1 - sum(real_all) / total:.0%}")
    passed = agree / total >= 0.85 and exact >= 6 and near == 8
    print(f"T3（{label}）→ {'通過' if passed else '不通過'}")
    return res


# ---------- T4：SLO 容量（照 profiling/capacity.py 的搜尋） ----------

def sim_capacity_run(args):
    gpu, p, classes, rate, seed, duration = args
    arr = poisson(rate, [(i, o, float(w)) for i, o, w in classes], duration, random.Random(seed))
    sims = simulate(gpu, p["theta"], p["o"], [(t, i, o, j) for j, (t, i, o) in enumerate(arr)], horizon=duration + 600)
    rows = [dict(sched_s=s["t_send"], start_ts=s["t_send"], ok=int(s["ok"] and s["e2e"] <= 600), ttft_s=s["ttft"],
                 tpot_s=s["tpot"], e2e_s=s["e2e"], out_tokens=s["n"]) for s in sims]  # loadgen 每筆 600 秒逾時
    return rows


def measure(gpu, p, classes, rate, duration=300.0, seed=0):
    """capacity.measure 的翻版：只因積壓不穩定而不合格時，換種子（+2000）再跑一次，兩次都不穩定才算。"""
    rows = sim_capacity_run((gpu, p, classes, rate, seed, duration))
    res = {n: E.slo_p95(rows, t1, t2, 0.0, duration, rate) for n, t1, t2 in SLOS}
    if any(r["p95_ttft"] <= t1 and r["p95_tpot"] <= t2 and not r["stable"] for (n, t1, t2), r in zip(SLOS, res.values())):
        rows2 = sim_capacity_run((gpu, p, classes, rate, seed + 2000, duration))
        for n, t1, t2 in SLOS:
            r = res[n]
            r["stable"] = r["stable"] or E.slo_p95(rows2, t1, t2, 0.0, duration, rate)["stable"]
            r["passed"] = bool(r["p95_ttft"] <= t1 and r["p95_tpot"] <= t2 and r["stable"])
    return res


def capacity_bucket(args):
    gpu, p, b, classes, duration = args
    runs, floor = {}, 20.0 / (duration - E.WARMUP_S)
    for name, _, _ in SLOS:
        n_new = 0
        while (rate := E.next_rate_slo({r: x[name]["passed"] for r, x in runs.items()}, START[gpu][b], floor,
                                         n_new)) is not None:
            runs[rate] = measure(gpu, p, classes, rate, duration)
            n_new += 1
    caps = {name: E.capacity_from({r: x[name]["passed"] for r, x in runs.items()}, floor) for name, _, _ in SLOS}
    return gpu, b, caps, {r: {n: dict(p95_ttft=x[n]["p95_ttft"], p95_tpot=x[n]["p95_tpot"], stable=x[n]["stable"],
                                      passed=x[n]["passed"]) for n in x} for r, x in sorted(runs.items())}


NU = PROF / "20261125t120618z-sweep-rtx4090/nu_merged_both_gpus.txt"


def nu_bucket(mix) -> dict:
    """T4 的對照（2026-12-08 審查 G8 後、叢集資料前寫定）：C_base = 0.7 × ν̂(分桶)，兩個 SLO 一樣。
    ν̂(分桶) = 1 / Σ_o w_o / ν̂(代表值, o)；代表值不在量測的輸入長度上時，1/ν̂ 依輸入長度線性內插。"""
    import re
    nu = {}
    for line in NU.read_text().splitlines():
        m = re.match(r"\((\d+), (\d+)\)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            i, o = int(m[1]), int(m[2])
            nu[("rtx5060", i, o)], nu[("rtx4090", i, o)] = float(m[3]), float(m[4])
    ins = sorted({i for _, i, _ in nu})
    out = {}
    for g in ("rtx5060", "rtx4090"):
        for b, cls in mix.items():
            def inv(o):
                lo = max(i for i in ins if i <= b)
                hi = min(i for i in ins if i >= b)
                if lo == hi:
                    return 1 / nu[(g, lo, o)]
                f = (b - lo) / (hi - lo)
                return (1 - f) / nu[(g, lo, o)] + f / nu[(g, hi, o)]
            w = sum(c for _, _, c in cls)
            out[(g, b)] = 0.7 / sum(c / w * inv(o) for _, o, c in cls)
    return out


def cmd_capacity(pool):
    params = load_params()
    mix = E.bucket_classes(TRACE)
    jobs = [(gpu, params[gpu], b, mix[b], 300.0) for gpu in params for b in sorted(mix)]
    out = {}
    for gpu, b, caps, runs in pool.map(capacity_bucket, jobs):
        out.setdefault(gpu, {})[str(b)] = dict(capacity=caps, runs={str(r): v for r, v in runs.items()})
    (OUT / "capacity.json").write_text(json.dumps(out, indent=1, default=str))
    print("T4 的預測 C_twin（req/s；照 capacity.py 的 D19 搜尋、同樣的 --start 與種子）")
    print(f"{'分桶':>6s} " + " ".join(f"{g}/{n:>7s}" for g in out for n, _, _ in SLOS))
    for b in sorted(mix):
        print(f"{b:6d} " + " ".join(f"{out[g][str(b)]['capacity'][n]['C']!s:>15s}" + ("" if out[g][str(b)]['capacity'][n]['converged'] else "*")
                                    for g in out for n, _, _ in SLOS))
    base = nu_bucket(mix)
    for g in out:
        for b in sorted(mix):
            out[g][str(b)]["C_base"] = base[(g, b)]
    (OUT / "capacity.json").write_text(json.dumps(out, indent=1, default=str))
    print("對照 C_base = 0.7 × ν̂（兩個 SLO 一樣）：" + "；".join(f"{g} " + "、".join(f"{b}: {base[(g, b)]:.3g}" for b in sorted(mix))
                                                 for g in out))
    for n, _, _ in SLOS:
        r = {b: (out["rtx4090"][str(b)]["capacity"][n]["C"] or 0) / max(out["rtx5060"][str(b)]["capacity"][n]["C"] or 1e-9, 1e-9)
             for b in sorted(mix)}
        print(f"  {n}: C4090 / C5060 = " + "、".join(f"{b}: {v:.2f}" for b, v in r.items()))


# ---------- 程式本身的檢查 ----------

def cmd_selfcheck():
    th, o = (0.009, 0.00008, 0.00005, 6e-8), 0.004
    # (ii) 每筆 TTFT、TPOT = θ·ΔG + o（混合長度、會排隊的 open loop）
    rng = random.Random(1)
    arr = [(rng.uniform(0, 20), rng.choice((128, 1024, 3072)), rng.choice((16, 64, 256)), j) for j in range(400)]
    sims = simulate("rtx5060", th, o, arr)
    x = np.array([*th, o])
    for s in sims:
        assert abs(np.dot(x, s["Ft"]) - s["ttft"]) < 1e-9 * max(1, s["ttft"]), s
        assert abs(np.dot(x, s["Fp"]) - s["tpot"]) < 1e-12 + 1e-9 * s["tpot"], s
    # (iii) c=1：TTFT = o + 每個 chunk 一步；TPOT = c0 + cd + ca × 平均 context
    for i in (128, 3072):
        r = simulate("rtx5060", th, o, closed=(1, 3, i, 64))[1]
        chunks = [2048, i - 2048] if i > 2048 else [i]
        ttft = o + sum(th[0] + th[1] * k for k in chunks)
        tpot = th[0] + th[2] + th[3] * (i + i + 62) / 2  # 第 2..64 個 token 的那一步：context 從 i 到 i+62
        assert abs(r["ttft"] - ttft) < 1e-12 and abs(r["tpot"] - tpot) < 1e-12, (i, r["ttft"], ttft, r["tpot"], tpot)
    # 閉迴路：上一筆的最後一個 token 之後 o 秒，下一筆才進引擎
    rs = simulate("rtx5060", th, o, closed=(1, 2, 128, 4))
    assert abs(rs[1]["t_send"] - rs[0]["e2e"]) < 1e-12, (rs[1]["t_send"], rs[0]["e2e"])
    print("OK  twin：每筆 TTFT/TPOT = θ·ΔG + o；c=1 跟手算一樣；閉迴路的下一筆在 client 看到最後一個 token 時送出")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["calibrate", "heldout", "replay", "replay-default", "capacity", "selfcheck"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scale", type=float, default=1.0, help="replay：每一步的時間乘上這個數（敏感度）")
    args = ap.parse_args(argv)
    if args.cmd == "selfcheck":
        return cmd_selfcheck()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.cmd == "calibrate":
            cmd_calibrate(pool)
        elif args.cmd == "heldout":
            cmd_heldout(pool)
        elif args.cmd == "replay":
            cmd_replay(pool, scale=args.scale)
        elif args.cmd == "replay-default":  # T3 的對照：未校準的 fake_vllm 預設值（4090 用 speed 3.7）
            d = {g: dict(theta=[v / s for v in (*THETA0[:3], 0.0)], o=0.0)
                 for g, s in (("rtx5060", 1.0), ("rtx4090", 3.7))}
            cmd_replay(pool, d, "default")
        else:
            cmd_capacity(pool)


if __name__ == "__main__":
    main()
