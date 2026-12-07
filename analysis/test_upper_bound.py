#!/usr/bin/env python3
"""docs/model_v2_nu.md（推導；docs/model.md 附錄 A 沿用）的數值驗證（Phase 2）：用隨機小例子試著推翻引理與定理。

1. 定理 1：兩種卡時，LP 最佳值 = 門檻型分配的最佳值（solve_two_types）。
2. LP：回傳的 x 可行且達到 λ、cap = 0 處 x = 0；任何隨機分流比例能撐的 λ 都不超過 LP。
3. 引理 3：Λ_RR 公式 = 「每類別平均分給每個 replica」的 λ。
4. 引理 1b：Λ_pool = 「各類別用同一組比例」能撐的最大 λ；Λ_RR ≤ Λ_pool ≤ Λ_thr。
5. 合併類別：組內同比例的分流，在原問題與合併後的問題上能撐的 λ 相同。
6. solve_two_types 遇到 0 容量會拒絕，不會默默算錯。
7. 引理 R5（docs/router.md 第 10 節）：兩種卡、每類別的速度比 ν_b/ν_s ∈ [lo, hi] 時，
   Λ_thr/Λ_pool ≤ (N_s + hi·N_b)/(N_s + lo·N_b) ≤ hi/lo；速度比全相同時兩者相等。

用法：.venv/bin/python analysis/test_upper_bound.py   （全部通過時印 OK）
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from upper_bound import merge_classes, pooled, round_robin, solve, solve_two_types  # noqa: E402

rng = np.random.default_rng(0)
TOL = 1e-7


def lam_of(x, cap, n, p):
    """固定分流比例 x[g,c] 時能撐的最大 λ = min_g N_g / Σ_c p_c x_gc / cap_gc（cap = 0 卻有流量 → 0）。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        load = np.where(p * x > 0, p * x / cap, 0.0).sum(axis=1)
    return min(n[g] / load[g] if load[g] > 0 else np.inf for g in range(len(n)))


def instance(G, C, zero=False):
    cap = rng.uniform(0.1, 10.0, (G, C)) * rng.choice([1.0, 0.1, 10.0], (G, 1))  # 卡型速度差到 100 倍
    if zero and G > 1:
        cap[rng.integers(0, G), rng.integers(0, C)] = 0.0  # 某卡型不能服務某類別
    n = rng.integers(1, 13, G).astype(float)
    p = rng.dirichlet(np.ones(C))
    return cap, n, p


def random_x(cap, C, G, blind=False):
    if blind:  # 不看類別：每種卡一個比例；有任何類別不能服務的卡型只能不用
        x = rng.random((G, 1)) * (cap > 0).all(axis=1, keepdims=True) * np.ones((G, C))
    else:
        x = rng.random((G, C)) * (cap > 0)
    s = x.sum(axis=0)
    return x / np.where(s > 0, s, 1.0), np.allclose(s > 0, True)


worst = 0.0
for trial in range(2000):
    C = int(rng.integers(1, 9))
    cap, n, p = instance(2, C)
    lam, x = solve(cap, n, p)
    lam2 = solve_two_types(cap[0], cap[1], n[0], n[1], p)  # 1. 定理 1
    worst = max(worst, abs(lam - lam2) / lam)
    assert abs(lam - lam2) <= TOL * lam, (trial, lam, lam2)

for trial in range(600):
    G, C = int(rng.integers(1, 5)), int(rng.integers(1, 9))
    cap, n, p = instance(G, C, zero=trial % 2 == 0)
    lam, x = solve(cap, n, p)
    # 2. LP 解本身
    assert np.allclose(x.sum(axis=0), 1.0, atol=1e-7) and x.min() >= -1e-9 and (x[cap == 0] == 0).all()
    assert lam_of(x, cap, n, p) >= lam * (1 - TOL), (trial, lam, lam_of(x, cap, n, p))
    for _ in range(30):
        xr, ok = random_x(cap, C, G)
        if ok:
            assert lam_of(xr, cap, n, p) <= lam * (1 + TOL), (trial, lam)
    # 3. 引理 3
    x_rr = np.tile(n[:, None] / n.sum(), (1, C))
    rr = round_robin(cap, n, p)
    assert abs(rr - lam_of(x_rr, cap, n, p)) <= 1e-9 * max(rr, 1), (trial, rr, lam_of(x_rr, cap, n, p))
    # 4. 引理 1b：Λ_pool 是「各類別同比例」的最佳值（等於把所有類別合成一類再解 LP）
    pool = pooled(cap, n, p)
    lam_one, _ = solve(*merge_classes(cap, p, np.zeros(C, int))[:1], n, [1.0])
    assert abs(pool - lam_one) <= TOL * max(pool, 1), (trial, pool, lam_one)
    for _ in range(30):
        xb, ok = random_x(cap, C, G, blind=True)
        if ok:
            assert lam_of(xb, cap, n, p) <= pool * (1 + TOL), (trial, pool)
    assert rr <= pool * (1 + TOL) and pool <= lam * (1 + TOL), (trial, rr, pool, lam)
    # 5. 合併類別：組內同比例 ⇔ 合併後的類別
    group = rng.integers(0, max(1, C // 2), C)
    group = np.unique(group, return_inverse=True)[1]
    cap_m, p_m = merge_classes(cap, p, group)
    lam_m, x_m = solve(cap_m, n, p_m)
    assert lam_m <= lam * (1 + TOL)  # 少了資訊不會更好
    assert abs(lam_of(x_m[:, group], cap, n, p) - lam_m) <= TOL * max(lam_m, 1), (trial, lam_m)

# 6. 0 容量交給 LP，不讓閉式解默默算錯（審查找到的例子：閉式解 10.0，LP 4.444）
try:
    solve_two_types([2, 3, 0], [1, 1, 1], 1, 2, [.5, .3, .2])
    raise AssertionError("solve_two_types 應該拒絕 0 容量")
except ValueError:
    pass
assert abs(solve(np.array([[2, 3, 0], [1, 1, 1.]]), [1, 2], [.5, .3, .2])[0] - 40 / 9) < 1e-9

# 7. 引理 R5：速度比的範圍限制了「看類別」的增益
worst7 = 0.0
for trial in range(2000):
    C = int(rng.integers(1, 7))
    lo = float(rng.uniform(0.2, 5))
    hi = lo * float(rng.uniform(1, 2.5)) if trial % 4 else lo  # 1/4 的例子速度比全相同
    small = rng.uniform(0.1, 10, C)
    r = rng.uniform(lo, hi, C)
    r[rng.integers(C)], r[rng.integers(C)] = lo, hi  # 兩端都出現，讓上界有機會是緊的
    cap, n = np.array([small, r * small]), [int(rng.integers(1, 13)), int(rng.integers(1, 13))]
    p = rng.dirichlet(np.ones(C))
    ratio = solve(cap, n, p)[0] / pooled(cap, n, p)
    bound = (n[0] + hi * n[1]) / (n[0] + lo * n[1])
    assert ratio <= bound * (1 + TOL) and bound <= hi / lo * (1 + TOL), (trial, ratio, bound)
    if hi == lo:
        assert abs(ratio - 1) <= TOL, (trial, ratio)
    worst7 = max(worst7, ratio / bound)

print(f"OK  (定理 1 最大相對誤差 {worst:.1e}，2000 個兩卡型例子；600 個 1–4 卡型例子，一半含 0 容量；引理 R5 2000 個例子，最緊時比值/上界 = {worst7:.3f})")

# 8. 三向分流（solve_admission）：負載 ≤ Λ* 時不退回、收下全部；超載時收下的量 = 各卡型用滿的上限，
#    而且不會比 fair_admission 少；fair 的每類退回比例相同。
from upper_bound import fair_admission, solve_admission  # noqa: E402

rng = np.random.default_rng(8)
for trial in range(300):
    C = int(rng.integers(2, 6))
    small = rng.uniform(0.5, 10, C)
    big = small * rng.uniform(2, 5, C)
    cap, n, p = np.array([small, big]), [int(rng.integers(1, 13)), int(rng.integers(1, 4))], rng.dirichlet(np.ones(C))
    best = solve(cap, n, p)[0]
    lam_under = 0.9 * best * p
    x, rej = solve_admission(cap, n, lam_under)
    assert np.allclose(rej, 0, atol=1e-6) and np.allclose(x.sum(axis=0), 1, atol=1e-6), (trial, rej)
    lam_over = 1.5 * best * p
    x, rej = solve_admission(cap, n, lam_over)
    xf, rejf = fair_admission(cap, n, lam_over)
    admitted, admitted_f = ((1 - rej) * lam_over).sum(), ((1 - rejf) * lam_over).sum()
    assert admitted >= admitted_f * (1 - TOL) and np.allclose(rejf, rejf[0]), (trial, admitted, admitted_f)
    for g in range(2):  # 不超過卡型的容量
        assert (x[g] * lam_over / cap[g]).sum() <= n[g] * (1 + TOL), trial
    assert np.allclose(x.sum(axis=0) + rej, 1, atol=1e-6)
print("OK  (三向分流：300 個例子，負載 0.9Λ* 不退回、1.5Λ* 時收下的請求數 ≥ 平均退回，容量不超過)")

# 9. docs/model.md 10.2：q(ρ) = cρ/(1−ρ) 時 q⁻¹(y) = y/(c+y)。速度比 k = s_5060/s_4090 固定，
#    A(s) = q⁻¹(kD/s − 1) / q⁻¹(D/s − 1) 在 0 < s < D 上 ≥ 1、隨 s 遞增，s → 0 時 → 1。
rng = np.random.default_rng(9)
for trial in range(2000):
    c, D, k = rng.uniform(0.1, 10), rng.uniform(0.05, 5), rng.uniform(1.01, 10)
    s = np.sort(rng.uniform(1e-4, 1, 50)) * D * 0.999
    qinv = lambda y: y / (c + y)  # noqa: E731
    A = qinv(k * D / s - 1) / qinv(D / s - 1)
    assert (A >= 1 - 1e-12).all() and (np.diff(A) >= -1e-9 * A[1:]).all(), (trial, c, D, k)
    assert abs(qinv(k * D / (D * 1e-6) - 1) / qinv(D / (D * 1e-6) - 1) - 1) < 1e-3
print("OK  (10.2 的 A(s)：2000 組 (c, D, k)，A ≥ 1、隨 s 遞增、s→0 時 → 1)")
