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
  D18 HackMD 12/06 的 SLO（2026-12-07 寫定，還沒有任何 μ 的資料）：一個類別在某個速率「合格」=
      (a) 穩態區間（排定時間 sched_s ≥ warmup，預設 30 秒）的請求裡，TTFT 的 p95 ≤ T_TTFT 且 TPOT 的 p95 ≤ T_TPOT，
          失敗的請求兩者都算無限大（同 D3），只有 1 個 token 的請求不算 TPOT；
      (b) 而且穩定：積壓一直變大時，跑久一點一定會超過，短時間的 p95 會高估容量。不穩定 = D4 的積壓斜率 > 速率的 1%
          **而且**顯著：斜率 / 標準誤 > 3，標準誤用殘差的 lag-1 自相關 ρ 放大 √((1+ρ)/(1−ρ))（AR(1) 修正）。
          只看斜率的話，短的量測會把 Poisson 的起伏判成不穩定（2026-12-07 在模擬器上 20 秒的量測發現，資料出現前修正）。
          ρ 截在 [0, 0.95]。只因為「不穩定」而不合格（p95 合格）時，換種子重跑一次確認，兩次都不穩定才算不合格：
          審查用模擬量到這個檢定的誤判率高於名目值（M/M/1 使用率 0.9 時 3.7%、0.95 時 8.7%），一次誤判就會把 C 截短。
      p95 用 numpy 的線性內插；失敗的請求用 1e9 秒代替無限大（線性內插碰到 ∞ 會得到 nan）。
      另外報告 bootstrap 95% 信賴區間（1000 次，描述性，不用來判定）。（D18 的補充都在 2026-12-07 審查後、任何 C 的資料前。）
  D19 容量 C 的搜尋（profiling/capacity.py）：所有 SLO 共用同一批量測。對每個 SLO：已知合格的最高速率 lo、
      不合格的最低速率 hi；還沒有不合格時從最高合格速率 ×1.5 往上，直到不合格；之後在幾何中點 √(lo·hi) 補量，
      直到 hi/lo ≤ 1.05。C = lo。要求合格與否對速率單調：lo ≥ hi 的矛盾（較高速率合格、較低不合格）照 D2 處理，
      取「第一個不合格速率的前一格」，並在結果標記 non_monotone。最小速率就不合格時往下 ÷1.5 補量，
      但不低於「穩態區間平均有 20 筆請求」的速率 floor = 20 / (duration − warmup)；在 floor 附近也不合格時 C = 0。
      每個 SLO 最多量 12 個速率；結果標記 converged（找到不合格的上一格且 hi/lo ≤ 1.05，或 C = 0）。
  D20 HackMD 的長度分桶：B1 = 輸入 ≤ 512（代表值 256）、B2 513–1024（768）、B3 1025–2048（1536）、B4 > 2048（3072）；
      輸入 < 128 的算 B1、> 4096 的算 B4。每個分桶的輸出照 Azure conv trace 在該分桶內的組成，對應到最近的
      64 / 256 / 1024（同 D6）。量容量與多卡實驗用同一組類別。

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
  python analysis/estimate.py p6  --whole <整張卡 decode> <整張卡 prefill> \
                                  --decode <切片 1> <切片 2> <切片 3> --prefill <切片 1> <切片 2> <切片 3>
  python analysis/estimate.py p7  <free 沒鄰居> <free 鄰居滿載> <capped 沒鄰居> <capped 鄰居滿載>
  （p6、p7 的參數可以是 CSV，也可以是 scripts/profile_incluster.sh 的結果目錄 results/profiling/<RUN_ID>）
其他預測（P3、C1、P4、P4b、P8）要合併好幾次實驗，直接 import 這個檔案的函式用。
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
    if not rows:
        return False, "沒有任何請求"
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


# ---------- HackMD 12/06：SLO 容量 C（D18–D20） ----------

BUCKETS = ((512, 256), (1024, 768), (2048, 1536), (10 ** 9, 3072))  # D20：(輸入上限, 代表值)
OUT_GRID = (64, 256, 1024)
WARMUP_S = 30.0


def bucket_of(in_len: int) -> int:
    """D20：輸入長度 → 分桶代表值。"""
    return next(rep for hi, rep in BUCKETS if in_len <= hi)


def bucket_classes(trace_path) -> dict[int, list[tuple[int, int, int]]]:
    """D20：{分桶代表值: [(代表值, 輸出格點, 筆數)]}，筆數 0 的不列。"""
    with open(trace_path, newline="") as f:
        mix = Counter((bucket_of(int(r["ContextTokens"])), nearest(int(r["GeneratedTokens"]), OUT_GRID))
                      for r in csv.DictReader(f))
    return {b: [(b, o, mix[(b, o)]) for o in OUT_GRID if mix[(b, o)]] for _, b in BUCKETS}


FAIL_S = 1e9  # D18：失敗的請求（線性內插碰到 inf 會得到 nan）


def _finite(vals) -> np.ndarray:
    return np.minimum(np.asarray(vals, float), FAIL_S)


def _p95_with_inf(vals) -> float:
    return float(np.percentile(_finite(vals), 95)) if len(vals) else math.inf


def bootstrap_p95(vals, n_boot=1000, seed=0) -> tuple[float, float]:
    """p95 的 bootstrap 95% 信賴區間（描述性）。"""
    v = _finite(vals)
    if v.size == 0:
        return math.inf, math.inf
    rng = np.random.default_rng(seed)
    qs = np.percentile(rng.choice(v, (n_boot, v.size)), 95, axis=1)
    return float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))


def backlog_trend(rows, t0, duration) -> tuple[float, float]:
    """D18(b)：D4 的積壓斜率與 AR(1) 修正後的標準誤（req/s）。"""
    grid = t0 + np.arange(duration / 2, duration + 1e-9, 1.0)
    sent = np.sort([r["start_ts"] for r in rows])
    done = np.sort([d for d in map(done_at, rows) if d is not None])
    b = (np.searchsorted(sent, grid, "right") - np.searchsorted(done, grid, "right")).astype(float)
    x = grid - grid[0]
    if len(x) < 4:
        return 0.0, math.inf
    slope, icpt = np.polyfit(x, b, 1)
    res = b - (slope * x + icpt)
    se = math.sqrt(res @ res / (len(x) - 2) / ((x - x.mean()) @ (x - x.mean())))
    rho = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if res.std() > 0 else 0.0
    rho = min(max(rho, 0.0), 0.95)
    return float(slope), se * math.sqrt((1 + rho) / (1 - rho))


def slo_p95(rows, t_ttft, t_tpot, t0, duration, rate, warmup=WARMUP_S) -> dict:
    """D18：一次 open-loop 量測在 (T_TTFT, T_TPOT) 下是否合格。rows 是同一個類別（分桶）的請求。"""
    steady = [r for r in rows if r["sched_s"] >= warmup]
    ttft = [r["ttft_s"] if r["ok"] else math.inf for r in steady]
    tpot = [(r["tpot_s"] if r["ok"] else math.inf) for r in steady if not (r["ok"] and r["out_tokens"] <= 1)]
    p_ttft, p_tpot = _p95_with_inf(ttft), _p95_with_inf(tpot)
    slope, se = backlog_trend(rows, t0, duration)
    stable = not (slope > 0.01 * rate and slope > 3 * se)
    return dict(n=len(steady), p95_ttft=p_ttft, p95_tpot=p_tpot, ci_ttft=bootstrap_p95(ttft), ci_tpot=bootstrap_p95(tpot),
                backlog_slope=slope, backlog_se=se, stable=stable, passed=bool(p_ttft <= t_ttft and p_tpot <= t_tpot and stable))


def next_rate(passed: dict[float, bool], floor: float = 0.0, tol=1.05, up=1.5, max_runs=12) -> float | None:
    """D19：下一個要量的速率；None = 停（收斂、到了 floor、或量了 max_runs 次）。passed = {速率: 是否合格}。"""
    rates = sorted(passed)
    if len(rates) >= max_runs:
        return None
    first_fail = next((r for r in rates if not passed[r]), None)
    if first_fail is None:
        return rates[-1] * up
    if first_fail == rates[0]:  # 最小的速率就不合格：往下補，不低於 floor
        nxt = rates[0] / up
        return None if nxt < floor else nxt
    lo = max(r for r in rates if r < first_fail)
    return None if first_fail / lo <= tol else math.sqrt(lo * first_fail)


def next_rate_slo(passed: dict[float, bool], start: float, floor: float, n_new: int, cap: int = 12) -> float | None:
    """capacity.py 的一步：這個 SLO 下一個要量的速率（四捨五入到 4 位）；None = 停。
    passed 含其他 SLO 量過的速率（共用量測）；上限是「這個 SLO 新量的」最多 cap 次（D19），
    不是全部的量測數（2026-12-08 審查：原本 next_rate 的 max_runs 把兩個 SLO 的量測加在一起算）。"""
    if n_new >= cap:
        return None
    rate = start if not passed else next_rate(passed, floor, max_runs=math.inf)
    if rate is None:
        return None
    rate = round(rate, 4)
    return None if rate in passed else rate  # 四捨五入後撞到量過的速率：已經收斂到格點精度


def capacity_from(passed: dict[float, bool], floor: float = 0.0, tol=1.05, up=1.5) -> dict:
    """D19：C = 第一個不合格速率的前一個合格速率（D2）；最低（已到 floor）就不合格時 C = 0。
    non_monotone = 更高的速率又合格了；converged = 找到夾住 C 的兩格且 hi/lo ≤ tol，或 C = 0。"""
    best, censored = highest_before_failure(passed)
    rates = sorted(passed)
    first_fail = next((r for r in rates if not passed[r]), None)
    non_mono = first_fail is not None and any(passed[r] for r in rates if r > first_fail)
    zero = best is None and rates and rates[0] / up < floor
    if zero:
        best = 0.0
    converged = bool(zero or (best is not None and not censored and first_fail / best <= tol))
    return dict(C=best, censored=censored, non_monotone=non_mono, first_fail=first_fail, zero=bool(zero),
                converged=converged)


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


def result_csv(path) -> Path:
    """CSV 本身，或 profile_incluster.sh 的結果目錄（裡面剛好一個結果 CSV，不算 _metrics、_points）。"""
    p = Path(path)
    if not p.is_dir():
        return p
    cs = sorted(c for c in p.glob("*.csv") if not c.name.endswith(("_metrics.csv", "_points.csv")))
    if len(cs) != 1:
        raise ValueError(f"{p} 裡有 {len(cs)} 個結果 CSV，要剛好 1 個")
    return cs[0]


def saturated_run(path) -> dict:
    """一次 open-loop 的飽和完成率（第 4 節最後一項；無效的結果會拒絕，D12）、類別與 t0。"""
    f = result_csv(path)
    rows, meta = load_rows(f), load_meta(f)
    rate, q = saturated_rate(rows, meta["t0_epoch"])
    if len(q) != 1:
        raise ValueError(f"{f} 不是單一類別：{q}")
    return dict(file=str(f), rate=rate, cls=next(iter(q)), t0=meta["t0_epoch"])


P6_MAX_T0_SPREAD = 10.0  # K 片同時開始：t0 最多相差幾秒（docs/research_log.md 2026-12-14，量測前寫定）


def p6_runs(whole_decode, whole_prefill, decode, prefill, max_spread=P6_MAX_T0_SPREAD) -> dict:
    """P6 從結果檔算：整張卡兩次、K 片同時跑的 decode / prefill 各 K 次（一片一個檔）。
    類別取自資料本身；同一組 K 片的 t0 相差超過 max_spread 秒時 spread_ok = False（結果只能當描述性）。"""
    wd, wp = saturated_run(whole_decode), saturated_run(whole_prefill)
    out = dict(whole={str(wd["cls"]): wd["rate"], str(wp["cls"]): wp["rate"]})
    sums = {}
    for name, paths, ref in (("decode", decode, wd), ("prefill", prefill, wp)):
        runs = [saturated_run(x) for x in paths]
        bad = [r["file"] for r in runs if r["cls"] != ref["cls"]]
        if bad:
            raise ValueError(f"{name} 的切片類別跟整張卡 {ref['cls']} 不同：{bad}")
        t0 = [r["t0"] for r in runs]
        sums[ref["cls"]] = sum(r["rate"] for r in runs)
        out[name] = dict(cls=str(ref["cls"]), per_slice=[r["rate"] for r in runs], sum=sums[ref["cls"]],
                         t0_spread_s=max(t0) - min(t0), spread_ok=max(t0) - min(t0) <= max_spread)
    out.update(p6(sums, {wd["cls"]: wd["rate"], wp["cls"]: wp["rate"]}, decode=wd["cls"], prefill=wp["cls"]))
    return out


def p7_runs(free_alone, free_loaded, capped_alone, capped_loaded) -> dict:
    """P7 從四份受害者切片的 sweep 結果算（CSV 或結果目錄）。"""
    rows = [load_rows(result_csv(x)) for x in (free_alone, free_loaded, capped_alone, capped_loaded)]
    tp = dict(zip(("free_alone", "free_loaded", "capped_alone", "capped_loaded"), map(tpot_p50, rows)))
    return dict(tpot_p50_s=tp, **p7(*rows))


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
    s = sub.add_parser("p6", help="切片的吞吐損失（K 片同時滿載的飽和完成率加總 / 整張卡）")
    s.add_argument("--whole", nargs=2, required=True, metavar=("DECODE", "PREFILL"), help="整張卡的兩次 loadgen")
    s.add_argument("--decode", nargs="+", required=True, help="decode 重類別：K 片同時跑，一片一個")
    s.add_argument("--prefill", nargs="+", required=True, help="prefill 重類別：同上")
    s.add_argument("--max-spread", type=float, default=P6_MAX_T0_SPREAD, help="同一組 K 片的 t0 最多相差幾秒")
    s = sub.add_parser("p7", help="切片的隔離（受害者切片 (128, 512)、c=1 的 TPOT p50，D11）")
    for k in ("free_alone", "free_loaded", "capped_alone", "capped_loaded"):
        s.add_argument(k)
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
    elif a.cmd == "p6":
        if len(a.decode) != len(a.prefill):
            raise SystemExit(f"--decode 有 {len(a.decode)} 片、--prefill 有 {len(a.prefill)} 片，要一樣多")
        r = p6_runs(*a.whole, a.decode, a.prefill, a.max_spread)
        print(json.dumps(r, indent=2))
        for name in ("decode", "prefill"):
            if not r[name]["spread_ok"]:
                print(f"注意：{name} 的 K 片 t0 相差 {r[name]['t0_spread_s']:.1f} 秒 > {a.max_spread} 秒，只能當描述性結果")
    elif a.cmd == "p7":
        print(json.dumps(p7_runs(a.free_alone, a.free_loaded, a.capped_alone, a.capped_loaded), indent=2))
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
