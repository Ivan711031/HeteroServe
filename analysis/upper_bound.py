"""固定硬體下的請求分配（docs/model_v2_nu.md 第 2–3 節；係數換成 SLO 容量 μ 的用法見 docs/model.md 第 5 節）。三個參考速率，由小到大：

    Λ_RR   = N_tot / max_g L_g     平均分給每個 replica（round-robin / 均勻隨機）的穩定門檻（引理 3）
    Λ_pool = Σ_g N_g / L_g         任何「不看類別」的路由器（含 P2C、JSQ）的穩定上界（引理 1b）
    Λ_thr  = LP 最佳值              任何路由器的穩定上界（引理 1）
另外 p2c_bound：隨機挑 d 個、選其中一個的路由器（Ray 預設的 P2C）的上界，≤ Λ_pool（docs/router.md 引理 R4）。
其中 L_g = Σ_c p_c / cap[g,c]（類型 g 的一個 replica 處理一個平均請求的時間）。

LP：max λ  s.t.  Σ_g y[g,c] = λ p[c]；Σ_c y[g,c] / cap[g,c] ≤ N[g]；y ≥ 0，cap[g,c] = 0 時 y[g,c] = 0。
cap 用飽和 throughput ν 時是上界；用 SLO 容量 μ 時只是在 A1-SLO 假設下的參考值（引理 2）。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def solve(cap, n, p) -> tuple[float, np.ndarray]:
    """回傳 (Λ*, x)，x[g,c] = 類別 c 分到卡 g 的比例（p_c = 0 的類別 x = 0）。cap 是 G×C。"""
    cap, n, p = (np.asarray(a, float) for a in (cap, n, p))
    G, C = cap.shape
    nv = G * C + 1  # 變數：y[g,c]（列優先）與 λ
    obj = np.zeros(nv)
    obj[-1] = -1.0
    a_eq = np.zeros((C, nv))
    for c in range(C):
        a_eq[c, [g * C + c for g in range(G)]] = 1.0
        a_eq[c, -1] = -p[c]
    a_ub = np.zeros((G, nv))
    for g in range(G):
        for c in range(C):
            if cap[g, c] > 0:
                a_ub[g, g * C + c] = 1.0 / cap[g, c]
    bounds = [(0.0, None if cap[g, c] > 0 else 0.0) for g in range(G) for c in range(C)] + [(0.0, None)]
    res = linprog(obj, A_ub=a_ub, b_ub=n, A_eq=a_eq, b_eq=np.zeros(C), bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    lam = res.x[-1]
    y = res.x[:-1].reshape(G, C)
    denom = lam * p
    x = np.divide(y, denom, out=np.zeros_like(y), where=denom > 0)
    return lam, x


def solve_two_types(cap_a, cap_b, n_a, n_b, p) -> float:
    """兩種卡的閉式解（定理 1），用來驗證 LP。依 r_c = cap_a/cap_b 由大到小排，前段給 A、後段給 B、
    至多一個類別拆開；逐一試每個拆開的位置。只接受 cap 全為正（0 容量的強制分配交給 solve）。O(C²)。"""
    cap_a, cap_b, p = (np.asarray(v, float) for v in (cap_a, cap_b, p))
    if not ((cap_a > 0).all() and (cap_b > 0).all()):
        raise ValueError("solve_two_types 只處理 cap 全為正；有 0 容量時用 solve")
    order = np.argsort(-(cap_a / cap_b), kind="stable")
    a = (p / cap_a)[order]  # 每單位 λ 在 A 上佔用的時間
    b = (p / cap_b)[order]
    best = 0.0
    for k in range(len(p)):  # 類別 k 拆開：比例 f 給 A
        a_pre, b_suf = a[:k].sum(), b[k + 1:].sum()
        f = (n_a * (b_suf + b[k]) - n_b * a_pre) / (n_a * b[k] + n_b * a[k])  # 兩邊剛好同時用滿
        f = min(1.0, max(0.0, f))
        la, lb = a_pre + f * a[k], b_suf + (1 - f) * b[k]
        best = max(best, min(n_a / la if la > 0 else np.inf, n_b / lb if lb > 0 else np.inf))
    return best


def per_replica_time(cap, p) -> np.ndarray:
    """L_g = Σ_c p_c / cap[g,c]；p_c = 0 的類別不算，cap = 0 而 p_c > 0 時 L_g = inf。"""
    cap, p = np.asarray(cap, float), np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p / cap, 0.0)
    return t.sum(axis=1)


def round_robin(cap, n, p) -> float:
    """引理 3：平均分給所有 replica 時的穩定門檻 Λ_RR = N_tot / max_g L_g（N_g = 0 的類型不算）。"""
    n = np.asarray(n, float)
    used = n > 0
    return float(n[used].sum() / per_replica_time(cap, p)[used].max())


def pooled(cap, n, p) -> float:
    """引理 1b：不看類別的路由器的穩定上界 Λ_pool = Σ_g N_g / L_g（L_g = inf 的類型貢獻 0）。"""
    return float((np.asarray(n, float) / per_replica_time(cap, p)).sum())


def p2c_bound(cap, n, p, d=2) -> float:
    """docs/router.md 引理 R4：每筆請求隨機挑 d 個 replica、從中選一個的路由器（power-of-d，不看類別）的穩定上界
    = min over 卡型的聯集 B 的 pooled(B) / P(d 個候選都在 B)，P = C(|B|, d) / C(N_tot, d)。
    B = 全部時就是 Λ_pool，所以結果 ≤ Λ_pool。"""
    from itertools import combinations
    from math import comb
    n = np.asarray(n, int)
    total = int(n.sum())
    best = pooled(cap, n, p)
    types = [g for g in range(len(n)) if n[g] > 0]
    for k in range(1, len(types)):
        for sub in combinations(types, k):
            nb = n.copy()
            nb[[g for g in types if g not in sub]] = 0
            q = comb(int(nb.sum()), d) / comb(total, d)
            if q > 0:
                best = min(best, pooled(cap, nb, p) / q)
    return float(best)


def merge_classes(cap, p, group) -> tuple[np.ndarray, np.ndarray]:
    """路由時只看得到部分資訊（例如只知道輸入長度、不知道輸出長度）時，把同一組的類別合併：
    在 A1 下，一組以同一比例分流，等於一個容量為 1 / Σ_o q_o / cap_o 的類別（q_o = 組內比例）。
    group[c] = 類別 c 所屬的組（0..K-1）。回傳 (合併後的 cap, 合併後的 p)。"""
    cap, p, group = np.asarray(cap, float), np.asarray(p, float), np.asarray(group)
    k = group.max() + 1
    p_m = np.array([p[group == j].sum() for j in range(k)])
    t = np.stack([per_replica_time(cap[:, group == j], p[group == j]) for j in range(k)], axis=1)
    with np.errstate(divide="ignore"):
        cap_m = np.where(np.isinf(t), 0.0, p_m / t)
    return cap_m, p_m


def solve_admission(cap, n, lam, weight=None) -> tuple[np.ndarray, np.ndarray]:
    """HackMD 12/06 第 1.2 節（三向分流，含退回）：到達率 lam[c] 固定、可能超過容量時，
    max Σ_c w_c Σ_g y[g,c]  s.t.  Σ_c y[g,c]/cap[g,c] ≤ N[g]，Σ_g y[g,c] ≤ lam[c]，y ≥ 0。
    weight=None 是 HackMD 的目標（收下的請求數）；給每類的 token 數就是 token goodput。
    回傳 (x, reject)：x[g,c] = 類別 c 送到卡 g 的比例，reject[c] = 退回的比例（x 的行和 + reject = 1）。"""
    cap, n, lam = (np.asarray(a, float) for a in (cap, n, lam))
    G, C = cap.shape
    w = np.ones(C) if weight is None else np.asarray(weight, float)
    obj = -np.tile(w, G)  # 變數 y[g,c]（列優先）
    a_cap = np.zeros((G, G * C))
    for g in range(G):
        for c in range(C):
            if cap[g, c] > 0:
                a_cap[g, g * C + c] = 1.0 / cap[g, c]
    a_dem = np.zeros((C, G * C))
    for c in range(C):
        a_dem[c, [g * C + c for g in range(G)]] = 1.0
    bounds = [(0.0, None if cap[g, c] > 0 else 0.0) for g in range(G) for c in range(C)]
    res = linprog(obj, A_ub=np.vstack([a_cap, a_dem]), b_ub=np.concatenate([n, lam]), bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    # Second stage: the accepted amount has many optimal splits (below capacity, any feasible split accepts everything),
    # and HiGHS returns a vertex that can fill one GPU type exactly to C while the others idle (stage 1.3, 2026-12-14).
    # Among the optimal splits take the one with the lowest max utilization θ (Σ_c y[g,c]/cap[g,c] ≤ θ·N[g]);
    # below capacity this is the no-rejection LP's split scaled down, above it θ = 1.
    best = -res.fun
    obj2 = np.zeros(G * C + 1)
    obj2[-1] = 1.0
    a2 = np.vstack([np.hstack([a_cap, -np.asarray(n, float)[:, None]]),
                    np.hstack([a_dem, np.zeros((C, 1))]),
                    np.concatenate([-np.tile(w, G), [0.0]])[None, :]])
    b2 = np.concatenate([np.zeros(G), lam, [-best * (1 - 1e-9)]])
    res2 = linprog(obj2, A_ub=a2, b_ub=b2, bounds=bounds + [(0.0, 1.0)], method="highs")
    y = (res2.x[:-1] if res2.status == 0 else res.x).reshape(G, C)
    x = np.divide(y, lam, out=np.zeros_like(y), where=lam > 0)
    return x, np.where(lam > 0, np.clip(1.0 - x.sum(axis=0), 0.0, 1.0), 0.0)  # λ = 0 的類別不算退回


def fair_admission(cap, n, lam) -> tuple[np.ndarray, np.ndarray]:
    """每個類別退回一樣的比例（不犧牲長請求）：φ = min(1, Λ*/λ)，分流用 Λ* 的 LP 解。λ = Σ lam，p = lam/λ。"""
    lam = np.asarray(lam, float)
    total = lam.sum()
    best, x = solve(cap, n, lam / total)
    phi = min(1.0, best / total)
    return phi * x, np.full(lam.shape, 1.0 - phi)
