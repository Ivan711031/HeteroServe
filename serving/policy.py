"""第二階段的路由策略（HackMD 12/06 2.1、2.2、2.4 + docs/model.md 10.2），只有狀態與決定、沒有 I/O。

profiling/fleet.py（負載產生器當路由器）與 serving/hetero_router.py（Ray Serve 的 RequestRouter）共用這一份，
所以叢集上兩種部署跑的是同一個演算法。

一筆請求的決定（choose）：
  1. 卡型（第一階段）：分桶 b 依 LP 的比例 x[g][b] 抽卡型 g（HackMD 2.0/1.2 的靜態分流）。
  2. 跨池（2.1）：池的負載 = 池內 in-flight token / (卡數 × 預算)。主池 > hi、另一池 < lo 時改送另一池；
     遲滯：開始溢流後，主池要降到 (hi + lo) / 2 以下才停，避免在門檻附近來回切換。
     另加截止時間的檢查（10.2）：預估 TTFT = (該卡排在前面的 prefill token + 這筆的輸入) / 該卡型的 prefill 速度，
     超過 deadline 的卡不收溢流——長請求不會被倒進 TTFT 一定超標的慢卡。
  3. 池內（2.2）：P2C，比較 Load = prefill token + α × 進行中的請求數（HackMD 的式子），選小的。
  4. 預算（2.4）：in-flight token（輸入 + 預估輸出）加上這筆會超過該卡預算的不選；整個池都滿了就回傳 None，
     呼叫端等有請求完成再試（不丟請求、不送進 vLLM 搶 KV）。
狀態：每張卡的 in-flight token、prefill token、請求數，由 on_routed / on_done 更新（路由器自己知道的部分）。
多個路由器時，每個只看得到自己送的；observe() 可以併入 replica 回報的快照（快照 + 快照之後自己送出／完成的差額），
見 docs/router.md 第 11 節。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class TypeProfile:
    prefill_tps: float  # 單筆、沒有排隊時的 prefill 速度（token/s），第一階段 c=1 的量測
    budget_tokens: float  # 2.4：一張卡 in-flight（輸入 + 預估輸出）token 的上限
    alpha: float = 64.0  # 2.2：一個進行中的請求折算成幾個 prefill token


@dataclass
class Load:
    tokens: float = 0.0  # in-flight 的輸入 + 預估輸出
    prefill: float = 0.0  # in-flight 的輸入（還在排隊或 prefill；ponytail: 不追蹤第一個 token，完成時才扣，同 HackMD 2.2）
    seqs: int = 0
    snap_t: float | None = None  # 最近一次 replica 回報的時間
    since: list = field(default_factory=list)  # 快照之後自己的變動 (t, dtokens, dprefill, dseqs)


class HeteroPolicy:
    def __init__(self, x: dict[str, dict[str, float]], grid: list[int], profiles: dict[str, TypeProfile],
                 out_est: dict[int, float], hi=0.8, lo=0.4, deadline: float | None = None,
                 spill=True, gate=True, rng: random.Random | None = None, upper: list[int] | None = None):
        self.x, self.grid, self.prof, self.out_est = x, list(grid), profiles, out_est
        self.upper = list(upper) if upper else None  # 分桶的輸入上限（D20）；None = 對到最近的格點（D6）
        self.hi, self.lo, self.deadline, self.spill_on, self.gate = hi, lo, deadline, spill, gate
        self.rng = rng or random.Random(0)
        self.rep: dict[str, str] = {}  # replica id → 卡型
        self.load: dict[str, Load] = {}
        self.spilling: dict[str, bool] = {}
        self.inflight: dict[object, tuple[str, float, float]] = {}  # request id → (replica, tokens, prefill)
        self.stats = dict(spill=0, deadline_block=0)

    # ---------- 狀態 ----------
    def set_replicas(self, rep: dict[str, str]):
        self.rep = dict(rep)
        for r in rep:
            self.load.setdefault(r, Load())

    def bucket(self, in_len: int) -> int:
        if self.upper:  # D20：第一個上限 ≥ in_len 的分桶，超過最後一個上限的算最後一個
            return next((b for b, hi in zip(self.grid, self.upper) if in_len <= hi), self.grid[-1])
        return min(self.grid, key=lambda b: abs(in_len - b))  # 最近的代表值（同 D6）

    def _apply(self, r: str, t: float | None, dtok: float, dpre: float, dseq: int):
        ld = self.load[r]
        ld.tokens, ld.prefill, ld.seqs = ld.tokens + dtok, ld.prefill + dpre, ld.seqs + dseq
        if ld.snap_t is not None and t is not None:
            ld.since.append((t, dtok, dpre, dseq))
            if len(ld.since) > 10000:  # 很久沒有快照時不要無限長大（最舊的丟掉，估計會偏，但快照一來就修正）
                del ld.since[:5000]

    def on_routed(self, req, r: str, in_len: int, t: float | None = None):
        tok = in_len + self.out_est.get(self.bucket(in_len), 0.0)
        self.inflight[req] = (r, tok, float(in_len))
        self._apply(r, t, tok, in_len, 1)

    def on_done(self, req, t: float | None = None):
        r, tok, pre = self.inflight.pop(req)
        self._apply(r, t, -tok, -pre, -1)

    def observe(self, r: str, tokens: float, prefill: float, seqs: int, t: float):
        """replica 在時間 t 回報的快照（含所有路由器的請求）；之後只加自己在 t 之後的變動。"""
        ld = self.load[r]
        keep = [e for e in ld.since if e[0] > t]
        ld.tokens = tokens + sum(e[1] for e in keep)
        ld.prefill = prefill + sum(e[2] for e in keep)
        ld.seqs = seqs + sum(e[3] for e in keep)
        ld.snap_t, ld.since = t, keep

    # ---------- 決定 ----------
    def score(self, r: str) -> float:
        ld, p = self.load[r], self.prof[self.rep[r]]
        return ld.prefill + p.alpha * ld.seqs

    def pool_util(self, g: str) -> float:
        rs = [r for r, t in self.rep.items() if t == g]
        return sum(self.load[r].tokens for r in rs) / (len(rs) * self.prof[g].budget_tokens) if rs else float("inf")

    def ttft_est(self, r: str, in_len: int) -> float:
        return (self.load[r].prefill + in_len) / self.prof[self.rep[r]].prefill_tps

    def fits(self, r: str, in_len: int) -> bool:
        tok = in_len + self.out_est.get(self.bucket(in_len), 0.0)
        ld = self.load[r]
        return not self.gate or ld.seqs == 0 or ld.tokens + tok <= self.prof[self.rep[r]].budget_tokens

    def _p2c(self, rs: list[str]) -> str:
        a, b = (rs * 2)[:2] if len(rs) < 2 else self.rng.sample(rs, 2)
        sa, sb = self.score(a), self.score(b)
        return self.rng.choice((a, b)) if sa == sb else (a if sa < sb else b)

    def _pick_in(self, g: str, in_len: int, check_deadline: bool) -> str | None:
        rs = [r for r, t in self.rep.items() if t == g and self.fits(r, in_len)]
        if check_deadline and self.deadline is not None:
            ok = [r for r in rs if self.ttft_est(r, in_len) <= self.deadline]
            if rs and not ok:
                self.stats["deadline_block"] += 1
            rs = ok
        return self._p2c(rs) if rs else None

    def primary(self, in_len: int) -> str:
        b = str(self.bucket(in_len))
        types = sorted({t for t in self.rep.values()})
        w = [self.x.get(g, {}).get(b, 0.0) for g in types]
        return self.rng.choices(types, w)[0] if sum(w) > 0 else self.rng.choice(types)

    def choose(self, in_len: int, g: str | None = None) -> str | None:
        """回傳 replica id；None = 先等（2.4 的閘門：能收的卡都滿了）。
        g = 這筆請求的主卡型；閘門重試時要傳同一個（每筆只抽一次），None 時現抽。"""
        g = g or self.primary(in_len)
        if self.spill_on:
            u = self.pool_util(g)
            if u > self.hi:
                self.spilling[g] = True
            elif u < (self.hi + self.lo) / 2:
                self.spilling[g] = False
            if self.spilling.get(g):
                for o in sorted({t for t in self.rep.values()} - {g}):
                    if self.pool_util(o) < self.lo:
                        r = self._pick_in(o, in_len, check_deadline=True)
                        if r is not None:
                            self.stats["spill"] += 1
                            return r
        return self._pick_in(g, in_len, check_deadline=False)
