"""第二階段的路由策略（HackMD 12/06 2.1–2.4 + docs/model.md 10.2），只有狀態與決定、沒有 I/O。

profiling/fleet.py（負載產生器當路由器）與 serving/hetero_router.py（Ray Serve 的 RequestRouter）共用這一份，
所以叢集上兩種部署跑的是同一個演算法。

一筆請求的決定（choose）：
  1. 卡型（第一階段）：分桶 b 依 LP 的比例 x[g][b] 抽卡型 g（HackMD 2.0/1.2 的靜態分流）。
  2. 跨卡型黏滯（2.3 情境 B）：這筆的前綴快取在比 g 慢的卡（5060）上、而且比 g 池任何一台快取的都長時，比較
     Cost_stay = T_queue(r_5060) + ΔL / prefill(5060)（ΔL = L_in − L_cached）與
     Cost_migrate = min over r_4090 of T_queue(r_4090) + (L_in − L_cached(r_4090)) / prefill(4090)
     （4090 沒有快取時就是 HackMD 的 L_in / prefill(4090)；遷移過一次之後 4090 有快取，後續輪次就不再回 5060）；
     r_5060 的 kv_usage < 75% 且剩餘 KV ≥ ΔL + 預估輸出、而且 Cost_stay < Cost_migrate 才留在原 5060，否則照常走 g。
  3. 跨池（2.1）：池的負載 = 池內 in-flight token / (卡數 × 預算)。
     正向溢流（主池比另一池慢）：主池 > hi 且另一池 < lo；
     反向填補（主池比另一池快）：主池排隊積壓（> hi 或 vLLM 有 waiting）且另一池 < lo，而且目標卡的即時剩餘 KV 放得下這筆。
     條件每筆重新判斷：不成立就立刻回到隔離（HackMD「立即恢復隔離」，沒有遲滯）。
     可選的截止時間檢查（10.2，deadline=None 時關閉）：預估 TTFT 超過 deadline 的卡不收溢流。
  4. 池內（2.2 + 2.3 情境 A）：P2C，比較 EffectiveLoad = prefill token − L_cached + α × 進行中的請求數，選小的；
     有前綴快取時，兩個候選是「快取最長的那台」與隨機另一台（命中的卡太擠時自然溢流到同池別台）。
  5. 預算（2.4）：in-flight token（輸入 + 預估輸出）加上這筆會超過該卡預算的不選，/metrics 的 kv_usage 已達 75%
     或剩餘 KV 放不下這筆的也不選；整個池都滿了就回傳 None，
     呼叫端等有請求完成再試（不丟請求、不送進 vLLM 搶 KV）。/metrics 的 num_preemptions_total 增加時，
     該卡型的預算 × 0.9（observe_metrics）。
狀態：每張卡的 in-flight token、prefill token、請求數，由 on_routed / on_done 更新（路由器自己知道的部分）；
前綴快取：每張卡一個 LRU（16 token 一塊、鏈式雜湊，容量 = 該卡的 KV token 數），送出時寫入（remember；
Ray 版在 replica 接受時的 on_request_routed 才寫，被拒絕的嘗試不算）；
kv_usage、waiting、preemption 由 observe_metrics 併入（背景輪詢 /metrics）。
多個路由器時，每個只看得到自己送的；observe() 可以併入 replica 回報的快照（快照 + 快照之後自己送出／完成的差額），
見 docs/router.md 第 11 節。
"""
from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass, field

BLOCK = 16  # HackMD 2.3：前綴每 16 token 一塊（同 vLLM 的 block_size）
KV_SAFE = 0.75  # HackMD 2.3：kv_usage < 75% 才黏滯


def block_hashes(seq, block: int = BLOCK) -> list[int]:
    """前綴的鏈式雜湊（第 k 塊的值含前面所有塊，同 vLLM 的 prefix caching），只算完整的塊。
    seq 是 token id 的 list，或文字（Ray Serve 端用 4 × BLOCK 個字元當一塊）。"""
    out, h = [], 0
    for k in range(len(seq) // block):
        h = hash((h, tuple(seq[k * block:(k + 1) * block])))
        out.append(h)
    return out


def bucket_of(in_len: int, grid: list[int], upper: list[int] | None = None) -> int:
    """輸入長度 → 分桶的代表值。"""
    if upper:  # D20：第一個上限 ≥ in_len 的分桶，超過最後一個上限的算最後一個
        return next((b for b, hi in zip(grid, upper) if in_len <= hi), grid[-1])
    return min(grid, key=lambda b: abs(in_len - b))  # 最近的代表值（同 D6）


@dataclass
class TypeProfile:
    prefill_tps: float  # 單筆、沒有排隊時的 prefill 速度（token/s），第一階段 c=1 的量測
    budget_tokens: float  # 2.4：一張卡 in-flight（輸入 + 預估輸出）token 的上限
    alpha: float = 64.0  # 2.2：一個進行中的請求折算成幾個 prefill token
    kv_tokens: float = 0.0  # KV 容量（token）：前綴 LRU 的大小、剩餘 KV 的換算；0 = 用 budget_tokens（偏保守）


@dataclass
class Load:
    tokens: float = 0.0  # in-flight 的輸入 + 預估輸出
    prefill: float = 0.0  # in-flight 的輸入（還在排隊或 prefill；ponytail: 不追蹤第一個 token，完成時才扣，同 HackMD 2.2）
    seqs: int = 0
    snap_t: float | None = None  # 最近一次 replica 回報的時間
    since: list = field(default_factory=list)  # 快照之後自己的變動 (t, dtokens, dprefill, dseqs)
    kv_usage: float | None = None  # /metrics：vllm:kv_cache_usage_perc（0–1）；None = 還沒讀到
    waiting: float = 0.0  # /metrics：vllm:num_requests_waiting
    preempt: float | None = None  # /metrics：vllm:num_preemptions_total（上一次讀到的值）


class HeteroPolicy:
    def __init__(self, x: dict[str, dict[str, float]], grid: list[int], profiles: dict[str, TypeProfile],
                 out_est: dict[int, float], hi=0.8, lo=0.4, deadline: float | None = None,
                 spill=True, gate=True, rng: random.Random | None = None, upper: list[int] | None = None,
                 sticky=True):
        self.x, self.grid, self.prof, self.out_est = x, list(grid), profiles, out_est
        self.upper = list(upper) if upper else None  # 分桶的輸入上限（D20）；None = 對到最近的格點（D6）
        self.hi, self.lo, self.deadline, self.spill_on, self.gate = hi, lo, deadline, spill, gate
        self.sticky = sticky
        self.rng = rng or random.Random(0)
        self.rep: dict[str, str] = {}  # replica id → 卡型
        self.load: dict[str, Load] = {}
        self.cache: dict[str, OrderedDict] = {}  # replica → 前綴塊的 LRU（2.3）
        self.kv_cap: dict[str, float] = {}  # replica → /metrics 的 KV 容量（token），有就蓋過 profile
        self.scale: dict[str, float] = {}  # 卡型 → 預算倍數（2.4 的 preemption 回饋）
        self.inflight: dict[object, tuple[str, float, float]] = {}  # request id → (replica, tokens, prefill)
        self.stats = dict(spill=0, deadline_block=0, kv_block=0, sticky=0, migrate=0, budget_cut=0)

    # ---------- 狀態 ----------
    def set_replicas(self, rep: dict[str, str]):
        self.rep = dict(rep)
        for r in rep:
            self.load.setdefault(r, Load())

    def bucket(self, in_len: int) -> int:
        return bucket_of(in_len, self.grid, self.upper)

    def _apply(self, r: str, t: float | None, dtok: float, dpre: float, dseq: int):
        ld = self.load[r]
        ld.tokens, ld.prefill, ld.seqs = ld.tokens + dtok, ld.prefill + dpre, ld.seqs + dseq
        if ld.snap_t is not None and t is not None:
            ld.since.append((t, dtok, dpre, dseq))
            if len(ld.since) > 10000:  # 很久沒有快照時不要無限長大（最舊的丟掉，估計會偏，但快照一來就修正）
                del ld.since[:5000]

    def on_routed(self, req, r: str, in_len: int, t: float | None = None, blocks: list[int] | None = None):
        tok = in_len + self.out_est.get(self.bucket(in_len), 0.0)
        self.inflight[req] = (r, tok, float(in_len))
        self._apply(r, t, tok, in_len, 1)
        if blocks:
            self.remember(r, blocks)

    def remember(self, r: str, blocks: list[int]):
        """2.3：記下這台現在有這段前綴（反過來插入：前綴的頭最新，LRU 先丟尾巴，同 vLLM）。"""
        c = self.cache.setdefault(r, OrderedDict())
        for h in reversed(blocks):
            c[h] = None
            c.move_to_end(h)
        while len(c) > self.cap_tokens(r) // BLOCK:
            c.popitem(last=False)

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

    def observe_metrics(self, r: str, kv_usage: float | None, preemptions: float, waiting: float = 0.0,
                        kv_tokens: float | None = None):
        """背景輪詢 vLLM /metrics 的結果（HackMD 2.4 第 3 點）。preemption 增加 → 該卡型預算 × 0.9（下限 0.3）。"""
        ld = self.load[r]
        if kv_tokens:
            self.kv_cap[r] = kv_tokens
        if ld.preempt is not None and preemptions > ld.preempt:
            g = self.rep[r]
            # ponytail: 只降不升（HackMD 只說「自動微調降低」）；長時間跑會越來越保守的話改成 AIMD
            self.scale[g] = max(0.3, self.scale.get(g, 1.0) * 0.9)
            self.stats["budget_cut"] += 1
        ld.kv_usage, ld.preempt, ld.waiting = kv_usage, preemptions, waiting

    # ---------- 估計 ----------
    def budget(self, r: str) -> float:
        g = self.rep[r]
        return self.prof[g].budget_tokens * self.scale.get(g, 1.0)

    def cap_tokens(self, r: str) -> float:
        p = self.prof[self.rep[r]]
        return self.kv_cap.get(r) or p.kv_tokens or p.budget_tokens

    def cached(self, r: str, blocks: list[int] | None) -> int:
        """L_cached(r)：這台上最長的已快取前綴（token）。"""
        c, n = self.cache.get(r), 0
        if c and blocks:
            for h in blocks:
                if h not in c:
                    break
                n += 1
        return n * BLOCK

    def t_queue(self, r: str) -> float:
        return self.load[r].prefill / self.prof[self.rep[r]].prefill_tps

    def kv_ok(self, r: str, need: float, safe: float = 1.0) -> bool:
        """即時剩餘 KV 放得下 need 個 token，而且 kv_usage < safe；沒有 /metrics 時用路由器自己的 in-flight 估使用率。"""
        ld, cap = self.load[r], self.cap_tokens(r)
        usage = ld.kv_usage if ld.kv_usage is not None else ld.tokens / cap
        return usage < safe and (1 - usage) * cap >= need

    def score(self, r: str, lc: int = 0) -> float:
        ld, p = self.load[r], self.prof[self.rep[r]]
        return ld.prefill - lc + p.alpha * ld.seqs  # EffectiveLoad 少了各台都一樣的 + L_in

    def pool_util(self, g: str) -> float:
        rs = [r for r, t in self.rep.items() if t == g]
        return sum(self.load[r].tokens for r in rs) / sum(self.budget(r) for r in rs) if rs else float("inf")

    def pool_waiting(self, g: str) -> float:
        return sum(self.load[r].waiting for r, t in self.rep.items() if t == g)

    def ttft_est(self, r: str, in_len: int) -> float:
        return (self.load[r].prefill + in_len) / self.prof[self.rep[r]].prefill_tps

    def fits(self, r: str, in_len: int) -> bool:
        """2.4 的閘門：token 預算，加上 /metrics 有讀到時的 KV 安全水位（空的卡一定收，避免卡死）。"""
        tok = in_len + self.out_est.get(self.bucket(in_len), 0.0)
        ld = self.load[r]
        if not self.gate or ld.seqs == 0:
            return True
        return ld.tokens + tok <= self.budget(r) and (ld.kv_usage is None or self.kv_ok(r, tok, KV_SAFE))

    # ---------- 決定 ----------
    def _p2c(self, rs: list[str], blocks: list[int] | None) -> str:
        lc = {r: self.cached(r, blocks) for r in rs} if blocks else {}
        m = max(lc.values()) if lc else 0
        best = self.rng.choice([r for r in rs if lc[r] == m]) if m > 0 else None  # 一樣長時隨機（例如共用的 system prompt）
        if best is not None:  # 2.3 情境 A：快取最長的那台 + 同池隨機另一台
            others = [r for r in rs if r != best]
            a, b = best, (self.rng.choice(others) if others else best)
        else:
            a, b = (rs * 2)[:2] if len(rs) < 2 else self.rng.sample(rs, 2)
        sa, sb = self.score(a, lc.get(a, 0)), self.score(b, lc.get(b, 0))
        return self.rng.choice((a, b)) if sa == sb else (a if sa < sb else b)

    def _pick_in(self, g: str, in_len: int, blocks=None, check_deadline=False, kv_need: float | None = None):
        rs = [r for r, t in self.rep.items() if t == g and self.fits(r, in_len)]
        if kv_need is not None:  # 2.1 反向填補：目標卡的即時剩餘 KV 要放得下
            ok = [r for r in rs if self.kv_ok(r, kv_need)]
            if rs and not ok:
                self.stats["kv_block"] += 1
            rs = ok
        if check_deadline and self.deadline is not None:
            ok = [r for r in rs if self.ttft_est(r, in_len) <= self.deadline]
            if rs and not ok:
                self.stats["deadline_block"] += 1
            rs = ok
        return self._p2c(rs, blocks) if rs else None

    def _stay(self, in_len: int, g: str, blocks: list[int]) -> str | None:
        """2.3 情境 B：前綴快取在比 g 慢的卡上時，留守或遷移；回傳留守的 replica，None = 照常走 g。"""
        tps = self.prof[g].prefill_tps
        best, lc = None, 0
        for r, t in self.rep.items():
            if t != g and self.prof[t].prefill_tps < tps:
                n = self.cached(r, blocks)
                if n > lc:
                    best, lc = r, n
        mig = [self.t_queue(r) + (in_len - self.cached(r, blocks)) / tps for r, t in self.rep.items() if t == g]
        if best is None or max((self.cached(r, blocks) for r, t in self.rep.items() if t == g), default=0) >= lc:
            return None  # 前綴不在慢卡、或 g 池已經有一樣長的（已經遷移過）：照常走 g（2.3 A 會挑有快取的那台）
        dl = in_len - lc
        out = self.out_est.get(self.bucket(in_len), 0.0)
        cost_migrate = min(mig) if mig else float("inf")
        cost_stay = self.t_queue(best) + dl / self.prof[self.rep[best]].prefill_tps
        if self.sticky and self.kv_ok(best, dl + out, KV_SAFE) and self.fits(best, in_len) and cost_stay < cost_migrate:
            self.stats["sticky"] += 1
            return best
        self.stats["migrate"] += 1  # sticky=False 時這類請求全部記成 migrate（跟 sticky=True 用同一個定義挑出來比）
        return None

    def primary(self, in_len: int) -> str:
        b = str(self.bucket(in_len))
        types = sorted({t for t in self.rep.values()})
        w = [self.x.get(g, {}).get(b, 0.0) for g in types]
        return self.rng.choices(types, w)[0] if sum(w) > 0 else self.rng.choice(types)

    def choose(self, in_len: int, g: str | None = None, blocks: list[int] | None = None) -> str | None:
        """回傳 replica id；None = 先等（2.4 的閘門：能收的卡都滿了）。
        g = 這筆請求的主卡型；閘門重試時要傳同一個（每筆只抽一次），None 時現抽。
        blocks = 這筆 prompt 的 block_hashes（2.3）；None = 不看前綴。"""
        g = g or self.primary(in_len)
        if blocks:
            r = self._stay(in_len, g, blocks)
            if r is not None:
                return r
        if self.spill_on:
            tok = in_len + self.out_est.get(self.bucket(in_len), 0.0)
            for o in sorted({t for t in self.rep.values()} - {g}):
                backfill = self.prof[o].prefill_tps < self.prof[g].prefill_tps  # 大卡 → 小卡
                busy = self.pool_util(g) > self.hi or (backfill and self.pool_waiting(g) > 0)
                if busy and self.pool_util(o) < self.lo:
                    r = self._pick_in(o, in_len, blocks, check_deadline=True, kv_need=tok if backfill else None)
                    if r is not None:
                        self.stats["spill"] += 1
                        return r
        return self._pick_in(g, in_len, blocks)
