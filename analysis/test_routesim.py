#!/usr/bin/env python3
"""routesim.py 的檢查（docs/router.md 的 Phase 2）：

1. processor sharing 正確：單一 replica、固定工作量 → 平均延遲 = w / (1 − ρ)（M/D/1-PS）。
2. 穩定門檻跟理論一致（toy 例子：Λ_RR = 24 < Λ_P2C 上界 ≈ 30.5 < Λ_pool ≈ 39.8 < Λ_thr = 48）：
   RR → Λ_RR（引理 3）、WRR → Λ_pool（引理 R0）、SB+JSW → Λ_thr（定理 R1）、SB+P2C → Λ_thr（猜想 R1'）、
   Ray 預設的 P2C → 引理 R4 的上界（這個例子裡上界是緊的）。
3. 只有一個路由器時，Ray 式快取裡有效的值永遠等於真實的請求數（docs/router.md 第 4 節）。
4. p2c_bound ≤ Λ_pool（隨機例子）。

用法：.venv/bin/python analysis/test_routesim.py   （約 15 秒）
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import routesim as S  # noqa: E402
from estimate import is_stable  # noqa: E402
from upper_bound import p2c_bound, pooled, round_robin, solve  # noqa: E402

# 1. M/D/1-PS：w = 1、λ = 0.5 → 平均延遲 2
rows = S.simulate([[1.0]], [1], [1.0], 0.5, 40000, "rr", seed=1)
mean = np.mean([r["e2e_s"] for r in rows if r["ok"] and r["start_ts"] > 1000])
assert abs(mean / 2.0 - 1) < 0.08, mean

# 2. 穩定門檻
NU, N, P = [[4.0, 1.0], [8.0, 6.0]], [12, 3], [0.5, 0.5]
lam_rr, lam_pool, lam_thr = round_robin(NU, N, P), pooled(NU, N, P), solve(NU, N, P)[0]
lam_p2c = p2c_bound(NU, N, P)
assert abs(lam_rr - 24) < 1e-9 and abs(lam_thr - 48) < 1e-6 and 39 < lam_pool < 40, (lam_rr, lam_pool, lam_thr)
assert abs(lam_p2c - 19.2 / (12 * 11 / (15 * 14))) < 1e-9  # B = 12 個 5060 型：19.2 / P(兩個候選都在 B)
D = 1500
cases = [("rr", {}, lam_rr), ("wrr", {}, lam_pool), ("sb", dict(within="jsw"), lam_thr),
         ("sb", dict(within="p2c"), lam_thr), ("p2c", {}, lam_p2c)]
for policy, kw, lam in cases:
    for f, want in ((0.9, True), (1.1, False)):
        rows = S.simulate(NU, N, P, f * lam, D, policy, seed=2, **kw)
        got = is_stable(rows, 0.0, D, f * lam)
        assert got == want, (policy, kw, f, got)
        print(f"{policy:4s} {kw.get('within', ''):4s} {f:.1f} × {lam:5.1f} → {'穩定' if got else '不穩定'}")

# 3. 一個路由器：快取裡有效的值永遠等於真實值（simulate 內部檢查）
for lam in (3, 30):
    S.simulate(NU, N, P, lam, 300, "p2c", R=1, ttl=10.0, seed=3, check_views=True)

# 4. p2c_bound ≤ Λ_pool
rng = np.random.default_rng(0)
for _ in range(200):
    G, C = rng.integers(1, 4), rng.integers(1, 4)
    nu, n, p = rng.uniform(0.1, 5, (G, C)), rng.integers(1, 6, G), rng.dirichlet(np.ones(C))
    assert p2c_bound(nu, n, p) <= pooled(nu, n, p) * (1 + 1e-12)

# 描述性：多個路由器的過時資訊（R-P3、R-P4 的機制在模型裡是否存在）
lam = 0.8 * lam_p2c  # R-P3 的負載：P2C 上界的 0.8 倍（這個例子裡上界是緊的）
for kappa in (None, [1 / 8, 1 / 8]):
    for R, ttl, push in ((1, 10.0, 0.0), (8, 0.0, 0.0), (8, 10.0, 0.0), (8, 10.0, 0.5)):
        v = [S.p99(S.simulate(NU, N, P, lam, 1200, "p2c", R=R, ttl=ttl, push=push, kappa=kappa, seed=sd), 200, 1200)
             for sd in (4, 5, 6)]
        print(f"p2c kappa={kappa and kappa[0]} R={R} ttl={ttl:4.1f} push={push}: P99 {np.mean(v):.3f} "
              f"[{min(v):.3f}, {max(v):.3f}]（描述性，3 個 seed）")
print("OK")
