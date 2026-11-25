#!/usr/bin/env python3
"""docs/model_v2_nu.md 第 4 節的估計方法，與第 5、7.3 節預測的通過條件。在任何量測資料出現前寫定，之後不改。

輸入是 profiling/ 和 scripts/ 產生的檔案：
  sweep.py               <out>.csv（每筆請求）、<out>_points.csv、<out>_meta.json
  loadgen.py             <out>.csv、<out>_meta.json（t0_epoch = 排定時間的 0 點）
  scripts/smoke_check.sh results/smoke/<時間>/<pod>.json

第 4、5 節沒寫明的細節，在這裡定下來（2026-11-23，還沒有任何資料；docs/research_log.md 有紀錄與審查經過）：
  D1 ν̂ 的時間窗：只算成功的請求，完成時間 t 滿足 t_a < t ≤ t_b。
     ν̂ 標成「已飽和」要有證據：至少兩個並發數有值、最大並發數有值，而且沒有比前一格高超過 5%。
     未飽和的 ν̂ 不能拿去用（saturated_nu 會拒絕）。
  D2 等比格點上的「最大速率」（μ̂、最大穩定速率）：從小往大，取第一個不合格速率的前一格。
     最小的速率就不合格時沒有值；一直沒有遇到不合格時只是下界，要再往上加速率，不能拿去判定。
     實驗也照這個順序跑，遇到不合格就停。
  D3 失敗的請求：SLO 達成率裡算不達標（分母是所有送出的請求）；積壓量裡算永遠沒完成。
  D4 積壓量 B(t)：在 [t0 + T/2, t0 + T] 每 1 秒取一點，用最小平方法求斜率（T = --duration）。
  D5 open-loop 的類別 = 實際送出的 (in_len, out_len)。
  D6 P2：Azure conv trace 的輸入、輸出長度，各自對應到距離最近（線性距離）的掃描格點，照第 5 節字面。
  D7 P6：ν^whole 用整張 4090 的飽和完成率（第 4 節最後一項），跟切片同一種量法；不用 sweep 的 ν̂。
  D8 P1：「預測邊界的相鄰一格」= 同一個 (in, out) 的並發數格點中，緊鄰預測邊界兩側的那兩格。
     max_num_seqs 預設 256：vLLM v0.29.0 對 < 70 GiB 的卡、OpenAI server 的預設值
     （vllm/engine/arg_utils.py get_batch_defaults）。
  D9 P1 的對照組 [c ≥ c0]：c0 從並發數格點加上「無限大」（全部預測不飽和）裡挑。
  D10 P5：「相差 > 20%」是相對於 K_whole；M = 整張 4090 容器內看到的 memory.total；
      util 取自 smoke JSON 的 gpu_memory_utilization；KV 不是 16-bit 或切片數不是 K 時拒絕。
      另外報告用各切片實際顯存算的預測值（描述性，不用來判定）。
  D11 P7：TPOT p50 只用 (128, 512)、c=1、steady、成功的請求；「比 free 高」是嚴格大於。
  D12 open-loop 結果有效的條件：(a) 送出延遲 lag_s 的 p99 ≤ 0.1 秒；(b) 除了逾時以外沒有失敗的請求。
      不符合時要重跑；μ̂、最大穩定速率、飽和完成率遇到無效的結果會拒絕。
  D13 P3、P6、P8 的單一類別容量都用飽和完成率（第 4 節最後一項，open-loop），跟混合負載同一種量法：
      P3 的 ν_lin、P6 的整張 4090、P8 的 G（5060、整張 4090、切片三種都是）。P4、P4b 照第 5 節用 sweep 的 ν̂。
  D14 叢集實驗（P4、P4b、P8）的負載：prefill 重的 (3072, 64) 與 decode 重的 (128, 1024) 各半，
      每筆獨立抽類別（同 P3）。這樣 G 需要的切片容量正好是 P6 量的那兩類。
  D15 P8a 的「無法區分」：G 與 1 的 ±15% 區間重疊時，也就是 1/1.353 < G < 1.353
      （第 7.3 節原本只寫 G < 1.353，漏了 G 很小的一側；2026-11-23 審查指出，資料出現前更正）。
  D16 C1 要在負載裡出現的每個類別都有達成率；有類別一筆都沒有時判定不能用。
  D17 一種卡有好幾份掃描（原本的 + 補量的）時，依給的順序，後面的檔案有的類別整個取代前面的（不跨檔合併並發數）；
      飽和與否只看取代後那份。2026-11-25 補量前寫定（docs/router.md 第 10 節）。

用法：
  python analysis/estimate.py nu  results/profile_rtx5060.csv
  python analysis/estimate.py p1  results/profile_rtx5060.csv
  python analysis/estimate.py p2  results/profile_rtx5060.csv results/profile_rtx4090.csv,results/profile_rtx4090_extra.csv \
                                  --trace data/AzureLLMInferenceTrace_conv.csv
  python analysis/estimate.py fractions --sweep 5060=results/profile_rtx5060.csv 4090=results/profile_rtx4090.csv \
                                  --n 5060=12 4090=3 --mix 3072x64=1 128x1024=1 [--out router.json]
  python analysis/estimate.py p5  --whole results/smoke/X/vllm-smoke-4090.json \
                                  --slices results/smoke/X/vllm-slice-k3-free-*.json
  python analysis/estimate.py run results/poisson_5060_r2.0.csv [--ttft 1.0 --tpot 0.1 --alpha 0.9]
其他預測（P3、C1、P4、P4b、P6、P7、P8）要合併好幾次實驗，直接 import 這個檔案的函式用。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kv_capacity import get, kv_bytes_per_token  # noqa: E402
from upper_bound import merge_classes, p2c_bound, pooled, round_robin, solve  # noqa: E402

BAND = 0.15
DISTINCT = (1 + BAND) / (1 - BAND)  # 1.353：兩個 ±15% 區間不重疊的門檻（P4、P8a）
MAX_NUM_SEQS = 256  # D8
SAT_WINDOW = (60.0, 240.0)  # 飽和完成率的時間窗（秒，從 t0 起算）
LAG_P99_MAX = 0.1  # D12
INTS = {"in_len", "out_len", "concurrency", "req_idx", "inflight", "ok", "out_tokens", "in_len_orig",
        "n_requests", "n_ok", "metric_samples"}
FLOATS = {"ttft_s", "tpot_s", "e2e_s", "start_ts", "sched_s", "lag_s", "wall_s", "kv_usage_max",
          "running_max", "waiting_max", "preemptions", "prefix_cache_hits"}


# ---------- 讀檔 ----------

def load_rows(path) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k in INTS or k in FLOATS:
                    r[k] = None if v == "" else (int(float(v)) if k in INTS else float(v))
            rows.append(r)
    return rows


def sibling(path, suffix) -> Path:
    p = Path(path)
    return p.with_name(p.stem + suffix)


def load_meta(path) -> dict:
    return json.loads(sibling(path, "_meta.json").read_text())


def kv_tokens(cache_config_info: dict) -> int:
    """K_g = num_gpu_blocks × block_size。"""
    return int(cache_config_info["num_gpu_blocks"]) * int(cache_config_info["block_size"])


def cls(r) -> tuple[int, int]:
    return r["in_len"], r["out_len"]


def done_at(r) -> float | None:
    return r["start_ts"] + r["e2e_s"] if r["ok"] else None


# ---------- 第 4 節：估計 ----------

def nu_hat(rows) -> dict:
    """closed-loop 掃描的 ν̂。回傳 {(in, out): {nu, X: {c: X_c}, saturated}}。
    X_c = 成功、且完成於 (t_a, t_b] 的請求數 / (t_b − t_a)；t_a、t_b = 第一筆 steady、drain 請求的送出時間（D1）。
    saturated = False 表示最大並發數的 X 比前一格高超過 5%，要加並發數再量。"""
    by = defaultdict(list)
    for r in rows:
        by[(*cls(r), r["concurrency"])].append(r)
    xs = defaultdict(dict)
    for (i, o, c), rs in by.items():
        steady = [r["start_ts"] for r in rs if r["phase"] == "steady"]
        drain = [r["start_ts"] for r in rs if r["phase"] == "drain"]
        x = math.nan
        if steady and drain and min(drain) > min(steady):
            ta, tb = min(steady), min(drain)
            x = sum(1 for r in rs if r["ok"] and ta < done_at(r) <= tb) / (tb - ta)
        xs[(i, o)][c] = x
    out = {}
    for k, x in xs.items():
        cs = sorted(x)
        valid = [v for v in x.values() if not math.isnan(v)]
        top_known = len(cs) > 1 and not math.isnan(x[cs[-1]]) and not math.isnan(x[cs[-2]])
        out[k] = dict(nu=max(valid) if valid else math.nan, X=x,
                      saturated=top_known and x[cs[-1]] <= 1.05 * x[cs[-2]])  # D1
    return out


def saturated_nu(table) -> dict:
    """nu_hat 的結果 → {(in, out): ν̂}；有未飽和的類別就拒絕（D1）。"""
    bad = sorted(k for k, v in table.items() if not v["saturated"])
    if bad:
        raise ValueError(f"這些類別的 ν̂ 未飽和或缺值，要加並發數再量：{bad}")
    return {k: v["nu"] for k, v in table.items()}


def sweep_nu(spec: str) -> dict:
    """逗號分隔的一份或多份掃描 → 飽和的 ν̂（D17：後面的檔案有的類別整個取代前面的）。"""
    table = {}
    for f in spec.split(","):
        table.update(nu_hat(load_rows(f)))
    return saturated_nu(table)


def highest_before_failure(passed: dict[float, bool]) -> tuple[float | None, bool]:
    """D2：回傳 (第一個不合格速率的前一格, 是否只是下界)。一直沒有不合格時是下界。"""
    best = None
    for rate in sorted(passed):
        if not passed[rate]:
            return best, False
        best = rate
    return best, True


def validity(rows) -> tuple[bool, str]:
    """D12：open-loop 結果是否有效，以及無效的原因。"""
    p99 = float(np.percentile([r["lag_s"] for r in rows], 99))
    bad = sum(1 for r in rows if not r["ok"] and "Timeout" not in (r.get("error") or ""))
    why = ([f"lag_s p99 = {p99:.3f} s > {LAG_P99_MAX} s（client 跟不上）"] if p99 > LAG_P99_MAX else []) + \
          ([f"{bad} 筆不是逾時的失敗"] if bad else [])
    return not why, "；".join(why)


def require_valid(rows):
    ok, why = validity(rows)
    if not ok:
        raise ValueError(f"結果無效（D12），要重跑：{why}")


def attainment(rows, t_ttft, t_tpot) -> float:
    """SLO 達成率；失敗的請求算不達標（D3）。"""
    good = sum(1 for r in rows if r["ok"] and r["ttft_s"] <= t_ttft and r["tpot_s"] <= t_tpot)
    return good / len(rows)


def attainment_by_class(rows, t_ttft, t_tpot) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[cls(r)].append(r)
    return {k: attainment(rs, t_ttft, t_tpot) for k, rs in sorted(by.items())}


def mu_hat(runs, t_ttft, t_tpot, alpha, nu) -> float | None:
    """runs = [(速率, rows)]，同一種卡、同一個類別，速率是比例 1.1 的等比格點。μ̂ = min(D2 的結果, ν̂)。"""
    for _, rows in runs:
        require_valid(rows)
    best, censored = highest_before_failure({rate: attainment(rows, t_ttft, t_tpot) >= alpha for rate, rows in runs})
    if best is not None and censored and best < nu:
        raise ValueError(f"到 {best} req/s 都還合格，μ̂ 只是下界：要再往上加速率")
    return None if best is None else min(best, nu)


def backlog_slope(rows, t0, duration) -> float:
    """D4：積壓量 B(t) = 已送出 − 已完成，在後半段的斜率（req/s）。"""
    grid = t0 + np.arange(duration / 2, duration + 1e-9, 1.0)
    sent = np.sort([r["start_ts"] for r in rows])
    done = np.sort([d for d in map(done_at, rows) if d is not None])
    b = np.searchsorted(sent, grid, "right") - np.searchsorted(done, grid, "right")
    return float(np.polyfit(grid - grid[0], b, 1)[0])


def is_stable(rows, t0, duration, rate) -> bool:
    return backlog_slope(rows, t0, duration) < 0.01 * rate


def max_stable_rate(runs) -> float | None:
    """runs = [(速率, rows, t0, duration)]；D2。"""
    for _, rows, _, _ in runs:
        require_valid(rows)
    best, censored = highest_before_failure({rate: is_stable(rows, t0, d, rate) for rate, rows, t0, d in runs})
    if censored:
        raise ValueError(f"到 {best} req/s 都還穩定，只是下界：要再往上加速率")
    return best


def saturated_rate(rows, t0) -> tuple[float, dict]:
    """飽和完成率 = 完成於 [t0+60, t0+240) 的成功請求數 / 180，以及這些請求的類別比例 q̂。"""
    require_valid(rows)
    a, b = SAT_WINDOW
    win = [cls(r) for r in rows if r["ok"] and t0 + a <= done_at(r) < t0 + b]
    n = len(win)
    return n / (b - a), {k: v / n for k, v in sorted(Counter(win).items())} if n else {}


# ---------- 第 5、7.3 節：預測 ----------

def p1(points, num_gpu_blocks, block_size, max_num_seqs=MAX_NUM_SEQS) -> dict:
    pts = [p for p in points if p["concurrency"] <= max_num_seqs]
    if any(p["preemptions"] is None or p["running_max"] is None for p in pts):
        raise ValueError("_points.csv 缺少 preemptions / running_max")
    key = lambda p: (p["in_len"], p["out_len"], p["concurrency"])  # noqa: E731
    pred = {key(p): p["concurrency"] * math.ceil((p["in_len"] + p["out_len"]) / block_size) > num_gpu_blocks
            for p in pts}
    obs = {key(p): p["preemptions"] > 0 or p["running_max"] < p["concurrency"] for p in pts}
    grids = defaultdict(list)
    for i, o, c in pred:
        grids[(i, o)].append(c)
    near = True
    for i, o, c in (k for k in pred if pred[k] != obs[k]):
        g = sorted(grids[(i, o)])
        kstar = next((j for j, cc in enumerate(g) if pred[(i, o, cc)]), len(g))  # 第一個預測飽和的格點
        near &= g.index(c) in (kstar - 1, kstar)  # D8
    wrong = sum(pred[k] != obs[k] for k in pred)
    acc = 1 - wrong / len(pred)
    cands = sorted({c for _, _, c in pred}) + [math.inf]  # D9
    base = max(sum((k[2] >= c0) == obs[k] for k in obs) / len(obs) for c0 in cands)
    return dict(n=len(pred), accuracy=acc, misses=wrong, misses_near_boundary=near,
                passed=acc >= 0.9 and near, baseline_accuracy=base, distinguishable=base < 0.9)


def nearest(v, grid):
    return min(grid, key=lambda g: abs(v - g))  # D6；同距離時取較小的格點


def trace_mix(trace_path, in_grid, out_grid) -> Counter:
    """D6：Azure trace 每筆請求對應到最近的 (in, out) 格點，回傳各格點的筆數。"""
    with open(trace_path, newline="") as f:
        return Counter((nearest(int(r["ContextTokens"]), in_grid),
                        nearest(int(r["GeneratedTokens"]), out_grid)) for r in csv.DictReader(f))


def p2(nu_small, nu_big, mix: Counter) -> dict:
    """nu_* = {(in, out): ν̂}（5060、4090）。用推論 1 把同一個輸入格點的輸出合併，r_i = 合併容量的比值。"""
    classes = sorted(mix)
    missing = [c for c in classes if c not in nu_small or c not in nu_big]
    if missing:
        raise ValueError(f"trace 有、掃描沒有的類別：{missing}")
    in_grid = sorted({i for i, _ in classes})
    cap = np.array([[nu_small[c] for c in classes], [nu_big[c] for c in classes]])
    p = np.array([mix[c] for c in classes], float)
    cap_m, _ = merge_classes(cap, p / p.sum(), [in_grid.index(i) for i, _ in classes])
    r = cap_m[1] / cap_m[0]
    mono = bool(all(r[k + 1] >= 0.95 * r[k] for k in range(len(r) - 1)))
    spread = float(r[-1] / r[0])
    return dict(in_grid=in_grid, r=r.tolist(), monotone=mono, spread=spread, passed=mono and spread >= 1.2)


def fractions(nus: dict, n: dict, mix: Counter) -> dict:
    """SB 路由器的分流比例（docs/router.md 第 2 節）。nus = {卡型: {(in, out): ν̂}}、n = {卡型: replica 數}、mix = {(in, out): 筆數}。
    路由器只看得到輸入長度：同一個輸入格點的輸出先用推論 1 合併（merge_classes），再解 LP。
    回傳 HeteroRouter 的 request_router_kwargs（卡型名要等於 replica 在 record_replica_metadata 回報的 "gpu"），
    以及同一組 ν̂ 下的參考門檻：R-P1 跟 WRR（Λ_pool）、P2C（引理 R4）能不能區分；知道輸出長度時的 Λ_thr（命題 R3）。"""
    types, classes = sorted(n), sorted(mix)
    missing = [(g, c) for g in types for c in classes if c not in nus[g]]
    if missing:
        raise ValueError(f"負載有、掃描沒有的 (卡型, 類別)：{missing}")
    in_grid = sorted({i for i, _ in classes})
    cap = np.array([[nus[g][c] for c in classes] for g in types])
    p = np.array([mix[c] for c in classes], float)
    p /= p.sum()
    nn = [n[g] for g in types]
    cap_m, p_m = merge_classes(cap, p, [in_grid.index(i) for i, _ in classes])
    lam, x = solve(cap_m, nn, p_m)
    x = np.where(x < 1e-9, 0.0, x)  # LP 的浮點殘值
    pool, p2c_ = pooled(cap_m, nn, p_m), p2c_bound(cap_m, nn, p_m)
    return dict(request_router_kwargs=dict(fractions={g: x[k].tolist() for k, g in enumerate(types)}, in_grid=in_grid),
                lam_thr=lam, lam_pool=pool, lam_p2c=p2c_, lam_rr=round_robin(cap_m, nn, p_m),
                lam_thr_known_out=solve(cap, nn, p)[0],
                distinct_vs_wrr=bool(lam / pool >= 1.05 / 0.85), distinct_vs_p2c=bool(lam / p2c_ >= 1.05 / 0.85))  # R-P1 的非平凡性


def p3(nu_mix, q_hat: dict, nu: dict) -> dict:
    """ν_lin = 1 / Σ q̂_c / ν_c，q̂ = 實際完成的類別比例；nu = 單一類別的飽和完成率（D13）。"""
    nu_lin = 1 / sum(q / nu[c] for c, q in q_hat.items())
    ratio = nu_mix / nu_lin
    vals = [nu[c] for c in q_hat]
    return dict(nu_lin=nu_lin, ratio=ratio, passed=0.85 <= ratio <= 1.15,
                a1a_violated=ratio > 1.15, a1b_violated=ratio < 0.85,
                excludes_arithmetic_mean=max(vals) / min(vals) >= 3.09)


def c1(rows, t_ttft, t_tpot, alpha, classes) -> dict:
    """classes = 負載裡應該出現的類別；有類別一筆都沒有時判定不能用（D16）。"""
    per = attainment_by_class(rows, t_ttft, t_tpot)
    return dict(per_class=per, static_usable=all(c in per and per[c] >= alpha - 0.05 for c in classes))


def p4(measured, cap, n, p) -> dict:
    """round-robin 的最大穩定到達率 vs Λ_RR(ν̂)。cap = G×C 的 ν̂，n = 各卡型數量，p = 類別比例。"""
    rr, pool = round_robin(cap, n, p), pooled(cap, n, p)
    return dict(lam_rr=rr, lam_pool=pool, ratio=measured / rr, passed=1 - BAND <= measured / rr <= 1 + BAND,
                distinguishable=pool / rr >= DISTINCT)


def p4b(measured, cap, n, p) -> dict:
    """P2C 的最大穩定到達率 vs 引理 R4 的上界 Λ_P2C（≤ Λ_pool；docs/model_v2_nu.md P4b 的更正）。"""
    bound = p2c_bound(cap, n, p)
    return dict(lam_p2c=bound, lam_pool=pooled(cap, n, p), ratio=measured / bound,
                passed=0.85 <= measured / bound <= 1.05)


def p5(k_whole, k_slices, mem_bytes, kv_bytes, util=0.85, slice_mem_bytes=None) -> dict:
    """預測 = K_whole − (K−1)(W+O)/b，O = util·M − W − K_whole·b。W 會消掉：= K·K_whole − (K−1)·util·M/b。
    slice_mem_bytes（各切片實際顯存）給的話，另外報告 K·K_whole − util·(K·M − ΣM_s)/b（描述性，D10）。"""
    k = len(k_slices)
    pred = k * k_whole - (k - 1) * util * mem_bytes / kv_bytes
    meas = sum(k_slices)
    out = dict(K=k, k_whole=k_whole, predicted=pred, measured=meas, proportional=k_whole,
               passed=abs(meas - pred) <= 0.1 * pred, distinguishable=abs(pred - k_whole) > 0.2 * k_whole)
    if slice_mem_bytes is not None:
        out["predicted_with_slice_mem"] = k * k_whole - util * (k * mem_bytes - sum(slice_mem_bytes)) / kv_bytes
    return out


def p6(sum_rate: dict, whole: dict, decode=(128, 1024), prefill=(3072, 64)) -> dict:
    """sum_rate[c] = K 片同時滿載的飽和完成率加總；whole[c] = 整張 4090 的飽和完成率（D7）。"""
    rd, rp = sum_rate[decode] / whole[decode], sum_rate[prefill] / whole[prefill]
    return dict(ratio_decode=rd, ratio_prefill=rp, passed=rd <= 0.8 and rp >= rd + 0.1,
                a4_violated=max(rd, rp) > 1.05)


def tpot_p50(rows, in_len=128, out_len=512, c=1) -> float:
    """D11：(128, 512)、c=1、steady、成功的請求的 TPOT 中位數。"""
    xs = [r["tpot_s"] for r in rows
          if r["ok"] and r["phase"] == "steady" and cls(r) == (in_len, out_len) and r["concurrency"] == c]
    if not xs:
        raise ValueError(f"沒有 ({in_len}, {out_len})、c={c} 的成功 steady 請求")
    return statistics.median(xs)


def p7(free_alone, free_loaded, capped_alone, capped_loaded) -> dict:
    """四份受害者切片的 sweep rows：(128, 512)、c=1，沒鄰居 / 鄰居滿載。"""
    fa, fl, ca, cl = map(tpot_p50, (free_alone, free_loaded, capped_alone, capped_loaded))
    return dict(ratio_free=fl / fa, ratio_capped=cl / ca, capped_alone_slower=ca > fa,
                passed=fl / fa >= 1.5 and cl / ca <= 1.2 and ca > fa)


def gain_g(cap_small, cap_big, cap_slice, p, k=3, n_small=12, n_big=3) -> float:
    """引理 5：G = Λ_RR(12 × 5060 + 3K × 切片) / Λ_RR(12 × 5060 + 3 × 4090)（D13）。"""
    return (round_robin([cap_small, cap_slice], [n_small, n_big * k], p)
            / round_robin([cap_small, cap_big], [n_small, n_big], p))


def p8(rr_sliced, rr_whole, p2c_sliced, p2c_whole, g) -> dict:
    a, b = rr_sliced / rr_whole, p2c_sliced / p2c_whole
    return dict(G=g, rr_ratio=a, p8a_passed=(1 - BAND) * g <= a <= (1 + BAND) * g,
                p8a_distinguishable=g >= DISTINCT or g <= 1 / DISTINCT, p2c_ratio=b, p8b_passed=b <= 1.05)  # D15


# ---------- CLI ----------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("nu", help="sweep 的 ν̂")
    s.add_argument("sweep")
    s = sub.add_parser("p1", help="KV 轉折點")
    s.add_argument("sweep")
    s.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    s = sub.add_parser("p2", help="比較優勢隨輸入長度")
    s.add_argument("sweep_5060", help="CSV；有補量時用逗號接在後面（D17）")
    s.add_argument("sweep_4090", help="同上")
    s.add_argument("--trace", required=True)
    s = sub.add_parser("fractions", help="sweep 的 ν̂ → SB 路由器的分流設定")
    s.add_argument("--sweep", nargs="+", required=True, metavar="卡型=CSV[,補量CSV]")
    s.add_argument("--n", nargs="+", required=True, metavar="卡型=replica 數")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--trace", help="Azure trace（D6 對應到格點）")
    g.add_argument("--mix", nargs="+", metavar="INxOUT=權重", help="例如 D14：3072x64=1 128x1024=1")
    s.add_argument("--out", help="寫成 JSON 檔")
    s = sub.add_parser("p5", help="切片的 KV 容量")
    s.add_argument("--whole", required=True)
    s.add_argument("--slices", nargs="+", required=True)
    s.add_argument("--k", type=int, default=3, help="切片數，要等於 --slices 的檔案數")
    s.add_argument("--util", type=float, default=0.85, help="smoke JSON 沒有 gpu_memory_utilization 時才用")
    s = sub.add_parser("run", help="一次 loadgen 的結果")
    s.add_argument("run")
    s.add_argument("--ttft", type=float)
    s.add_argument("--tpot", type=float)
    s.add_argument("--alpha", type=float)
    a = ap.parse_args(argv)

    if a.cmd == "nu":
        if load_meta(a.sweep)["args"].get("rounds", 0) < 8:
            print("注意：第 4 節要求 sweep.py --rounds 8")
        for (i, o), v in sorted(nu_hat(load_rows(a.sweep)).items()):
            xs = " ".join(f"c={c}:{x:.3f}" for c, x in sorted(v["X"].items()))
            print(f"in={i:5d} out={o:5d} ν̂={v['nu']:.3f} req/s {'' if v['saturated'] else '未飽和 '}| {xs}")
    elif a.cmd == "p1":
        cc = load_meta(a.sweep)["cache_config_info"]
        print(json.dumps(p1(load_rows(sibling(a.sweep, "_points.csv")), int(cc["num_gpu_blocks"]),
                            int(cc["block_size"]), a.max_num_seqs), indent=2))
    elif a.cmd == "p2":
        small, big = sweep_nu(a.sweep_5060), sweep_nu(a.sweep_4090)
        mix = trace_mix(a.trace, sorted({i for i, _ in small}), sorted({o for _, o in small}))
        print(json.dumps(p2(small, big, mix), indent=2))
    elif a.cmd == "fractions":
        nus = {g: sweep_nu(f) for g, f in (kv.split("=", 1) for kv in a.sweep)}
        n = {g: int(v) for g, v in (kv.split("=", 1) for kv in a.n)}
        if set(n) != set(nus):
            raise SystemExit(f"--sweep 與 --n 的卡型不同：{sorted(nus)} vs {sorted(n)}")
        if a.trace:
            first = next(iter(nus.values()))
            mix = trace_mix(a.trace, sorted({i for i, _ in first}), sorted({o for _, o in first}))
        else:
            mix = Counter({tuple(int(v) for v in c.split("x")): float(w) for c, w in (kv.split("=") for kv in a.mix)})
        res = json.dumps(fractions(nus, n, mix), indent=2)
        print(res)
        if a.out:
            Path(a.out).write_text(res + "\n")
    elif a.cmd == "p5":
        whole = json.loads(Path(a.whole).read_text())
        slices = [json.loads(Path(f).read_text()) for f in a.slices]
        if len(slices) != a.k:
            raise SystemExit(f"--slices 有 {len(slices)} 個檔案，--k 是 {a.k}")
        for d in (whole, *slices):  # kv_bytes_per_token 假設 16-bit KV
            if d["cache_config_info"].get("cache_dtype", "auto") not in ("auto", "bfloat16", "float16"):
                raise SystemExit(f"{d['pod']} 的 cache_dtype 不是 16-bit")
        util = float(whole["cache_config_info"].get("gpu_memory_utilization", a.util))
        b = kv_bytes_per_token(get(f"https://huggingface.co/{whole['model']}/resolve/main/config.json"))
        print(json.dumps(p5(kv_tokens(whole["cache_config_info"]),
                            [kv_tokens(s["cache_config_info"]) for s in slices],
                            whole["mem_total_mib"] * 2 ** 20, b, util,
                            [s["mem_total_mib"] * 2 ** 20 for s in slices]), indent=2))
    elif a.cmd == "run":
        meta, rows = load_meta(a.run), load_rows(a.run)
        ok, why = validity(rows)
        print(f"requests={len(rows)} failed={sum(1 for r in rows if not r['ok'])} "
              f"{'有效' if ok else '無效（D12），要重跑：' + why}")
        t0, dur, rate = meta["t0_epoch"], meta["args"]["duration"], meta["args"].get("rate")
        if rate:
            slope = backlog_slope(rows, t0, dur)
            print(f"backlog slope={slope:.4f} req/s（門檻 {0.01 * rate:.4f}）→ {'穩定' if slope < 0.01 * rate else '不穩定'}")
        if dur >= SAT_WINDOW[1] and ok:
            sat, q = saturated_rate(rows, t0)
            print(f"飽和完成率={sat:.3f} req/s q̂={q}")
        if a.ttft is not None and a.tpot is not None:
            att = attainment(rows, a.ttft, a.tpot)
            print(f"SLO 達成率={att:.4f}" + (f" → {'合格' if att >= a.alpha else '不合格'}" if a.alpha else ""))
            print(f"各類別：{attainment_by_class(rows, a.ttft, a.tpot)}")


if __name__ == "__main__":
    main()
