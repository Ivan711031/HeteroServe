#!/usr/bin/env python3
"""docs/router.md 第 2、4 節的離散事件模擬器（Phase 2 用來檢查定理與猜想，之後由量到的 ν̂ 產生 R-P3、R-P4 的預測值）。

模型：
- replica = processor sharing：有 n 個請求時每個以 min(1/n, kappa[g]) 的速率處理。
  kappa = 單一請求的速率上限（batch 小時跑不滿，A6）；預設 1，即只有一個請求也全速，比 A6 強。
  R-P3、R-P4 之前要用量到的單筆延遲校正 kappa（docs/router.md 第 5 節）。
  類別 c 的請求在卡型 g 上的工作量 = 1 / nu[g][c]。
- Poisson 到達，速率 lam；每筆獨立抽類別（比例 p）、獨立抽路由器（R 個平分）。
- 路由器對 replica 的快取照 Ray Serve 2.60（docs/router.md 第 1 節）：
  送出時用 replica 回傳的真實值覆蓋；自己的請求完成時減一並刷新時間；超過 T 秒沒更新就失效。
  P2C 的兩個候選只要有一個有效，就只在有效的裡面選，失效的在背景探測（只寫進快取，不參與這次決定）；
  兩個都失效才當場探測（request_router.py 的 _select_from_candidate_replicas）。
  push > 0 時，每 push 秒把所有路由器的快取更新成真實值（推送式，R-P4）。
  metric="work" 時快取的值不會隨服務進度遞減，所以只適合 ttl=0 或 push（模擬器的限制）。
- 到達與路由用兩個獨立的亂數流：同一個 seed 下，不同路由器看到的是同一串到達（可以成對比較）。

路由規則（policy）：
  rr        所有 replica 輪流（每個路由器各自輪）
  wrr       依 y_g ∝ 1/L_g 的權重隨機挑 replica（引理 R0）
  p2c       隨機挑兩個 replica，選快取值較小的（Ray 預設；metric="count" 或 "work"）
  sb        類別 c 以機率 x[g][c] 選卡型（x = LP 的解），再在同型內：
            within="jsw"（剩餘工作量最少，準確值）或 "p2c"（同上 p2c，在同型內）

輸出的每筆請求格式跟 loadgen.py 相同（start_ts、e2e_s、ok……），可以直接用 estimate.py 的 backlog_slope 等函式。
"""
from __future__ import annotations

import heapq
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from upper_bound import per_replica_time, solve  # noqa: E402


class Replica:
    """processor sharing，用虛擬時間 V：有 n 個請求時 V 以 1/n 的速率前進，請求在 V 到達 finish 時完成。"""

    def __init__(self, g, kappa=1.0):
        self.g, self.V, self.t, self.kappa = g, 0.0, 0.0, kappa
        self.jobs: list[tuple[float, int]] = []  # (finish 的虛擬時間, 請求編號)
        self.sum_finish = 0.0
        self.ver = 0

    def rate(self):
        return min(1.0 / len(self.jobs), self.kappa)  # 每個請求的速率

    def advance(self, now):
        if self.jobs:
            self.V += (now - self.t) * self.rate()
        self.t = now

    def count(self):
        return len(self.jobs)

    def work(self):
        return self.sum_finish - len(self.jobs) * self.V  # 剩餘工作量總和

    def next_done(self):
        return self.t + (self.jobs[0][0] - self.V) / self.rate() if self.jobs else math.inf


class View:
    """一個路由器對所有 replica 的快取（Ray 的 ReplicaQueueLengthCache 加上送出與完成時的更新）。"""

    def __init__(self, n, ttl):
        self.val = [None] * n
        self.ts = [-math.inf] * n
        self.ttl = ttl

    def get(self, i, now):
        return None if self.val[i] is None or now - self.ts[i] > self.ttl else self.val[i]

    def set(self, i, v, now):
        self.val[i], self.ts[i] = v, now


def simulate(nu, n, p, lam, duration, policy, *, R=1, ttl=10.0, push=0.0, metric="count",
             within="p2c", x=None, kappa=None, seed=0, check_views=False):
    """回傳每筆請求的 dict 列表。nu、n、p 同 upper_bound；policy 見模組說明。
    kappa[g]：卡型 g 單一請求的速率上限（預設全為 1）。check_views：R=1、metric=count 時檢查快取永遠等於真實值。"""
    nu, n, p = np.asarray(nu, float), np.asarray(n, int), np.asarray(p, float)
    rng = random.Random(seed)  # 到達、類別、分給哪個路由器
    rrng = random.Random(f"{seed}-route")  # 路由決定
    kappa = [1.0] * len(n) if kappa is None else kappa
    reps = [Replica(g, kappa[g]) for g in range(len(n)) for _ in range(n[g])]
    by_type = [[i for i, r in enumerate(reps) if r.g == g] for g in range(len(n))]
    work = 1.0 / np.where(nu > 0, nu, np.nan)  # cap = 0 → NaN，路由到那裡會出錯
    if policy == "sb" and x is None:
        x = solve(nu, n, p)[1]
    if policy == "wrr":
        lg = per_replica_time(nu, p)
        wts = [1.0 / lg[r.g] for r in reps]
    views = [View(len(reps), ttl) for _ in range(R)]
    rr_next = [rrng.randrange(len(reps)) for _ in range(R)]
    classes = list(range(len(p)))

    def metric_of(i):
        return reps[i].count() if metric == "count" else reps[i].work()

    def probe(r, i, now):
        reps[i].advance(now)
        v = metric_of(i)
        views[r].set(i, v, now)
        return v

    def lowest(pairs):
        best, best_v = None, math.inf
        for i, v in pairs:
            if v < best_v or (v == best_v and rrng.random() < 0.5):
                best, best_v = i, v
        return best

    def p2c(r, cands, now):
        pick = cands if len(cands) <= 2 else rrng.sample(cands, 2)
        cached = [(i, views[r].get(i, now)) for i in pick]
        valid = [(i, v) for i, v in cached if v is not None]
        if check_views:
            for i, v in valid:
                assert v == metric_of(i), (i, v, metric_of(i))
        if valid:  # Ray：有快取就只在有快取的裡面選，其餘在背景探測
            for i, v in cached:
                if v is None:
                    probe(r, i, now)
            return lowest(valid)
        return lowest([(i, probe(r, i, now)) for i in pick])

    def route(r, c, now):
        if policy == "rr":
            i = rr_next[r]
            rr_next[r] = (i + 1) % len(reps)
            return i
        if policy == "wrr":
            return rrng.choices(range(len(reps)), wts)[0]
        if policy == "p2c":
            return p2c(r, list(range(len(reps))), now)
        if policy == "sb":
            g = rrng.choices(range(len(n)), [x[h][c] for h in range(len(n))])[0]
            if within == "jsw":  # 準確的剩餘工作量（oracle，路由器實際上看不到）
                for i in by_type[g]:
                    reps[i].advance(now)
                return min(by_type[g], key=lambda i: (reps[i].work(), rrng.random()))
            return p2c(r, by_type[g], now)
        raise ValueError(policy)

    events: list[tuple] = []  # (時間, 種類, 資料)
    t = rng.expovariate(lam)
    if t < duration:
        heapq.heappush(events, (t, 0, None))
    if push > 0:
        heapq.heappush(events, (push, 2, None))
    rows: list[dict] = []
    owner: dict[int, tuple[int, int, float]] = {}  # 請求編號 → (路由器, replica, 該請求的 metric 貢獻)

    def schedule(i):
        reps[i].ver += 1
        nd = reps[i].next_done()
        if nd < math.inf:
            heapq.heappush(events, (nd, 1, (i, reps[i].ver)))

    while events:
        now, kind, data = heapq.heappop(events)
        if now > duration:
            break
        if kind == 0:  # 到達
            c = rng.choices(classes, p)[0]
            r = rng.randrange(R)
            i = route(r, c, now)
            w = work[reps[i].g][c]
            if not w == w:  # NaN：路由到容量 0 的卡型
                raise RuntimeError(f"類別 {c} 被送到容量 0 的卡型 {reps[i].g}")
            rep = reps[i]
            rep.advance(now)
            k = len(rows)
            heapq.heappush(rep.jobs, (rep.V + w, k))
            rep.sum_finish += rep.V + w
            rows.append(dict(start_ts=now, e2e_s=None, ok=0, error="Timeout", lag_s=0.0,
                             in_len=c, out_len=0, gpu=rep.g, replica=i, router=r))
            owner[k] = (r, i, 1.0 if metric == "count" else w)
            views[r].set(i, metric_of(i), now)  # 送出時 replica 回傳真實值
            schedule(i)
            t = now + rng.expovariate(lam)
            if t < duration:
                heapq.heappush(events, (t, 0, None))
        elif kind == 1:  # 完成
            i, ver = data
            if ver != reps[i].ver:
                continue
            rep = reps[i]
            rep.advance(now)
            fin, k = heapq.heappop(rep.jobs)
            rep.sum_finish = rep.sum_finish - fin if rep.jobs else 0.0  # 清空時歸零，免得浮點殘值影響 JSW 的平手
            rows[k].update(e2e_s=now - rows[k]["start_ts"], ok=1, error="")
            r, _, contrib = owner.pop(k)
            v = views[r].get(i, now)
            if v is not None:  # Ray：只有值還有效時才減，並刷新時間
                views[r].set(i, max(0.0, v - contrib), now)
            schedule(i)
        else:  # 推送
            for i, rep in enumerate(reps):
                rep.advance(now)
                for vw in views:
                    vw.set(i, metric_of(i), now)
            heapq.heappush(events, (now + push, 2, None))
    return rows


def p99(rows, t0, end):
    """t0 之後到達的請求的 P99 延遲；到 end 還沒完成的以 end − 到達時間計（下界），所以不穩定時也不會看起來太好。"""
    xs = [r["e2e_s"] if r["ok"] else end - r["start_ts"] for r in rows if r["start_ts"] >= t0]
    return float(np.percentile(xs, 99)) if xs else math.nan
