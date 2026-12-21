#!/usr/bin/env python3
"""多卡分流比較：負載產生器自己當路由器，把 Poisson 請求依策略分給好幾個 vLLM（沒有額外的轉送）。

用來回答「baseline 對 baseline + LP 分流」（docs/model.md 第 6 節 Q3 的簡化版）。
路由的決定在送出前做完，跟負載產生器同一個行程，所以各策略之間唯一的差別就是選哪一台。

策略（--policy）：
  rr        所有 backend 輪流（不看卡型、不看請求），baseline
  weighted  依卡型速度加權隨機：卡型 g 的每一台拿到的比例 ∝ plan["type_weight"][g]（不看請求）
  lp        類別 c（= 輸入長度）以機率 plan["x"][g][c] 選卡型 g，同卡型內均勻隨機（docs/model.md 5.5）
  lp_admit  HackMD 12/06「Static LP - Threshold + Admission Control」：先依這個速率解含退回的 LP
            （analysis/upper_bound.solve_admission；plan 要由 --capacity 產生），類別 c 以機率 reject[c] 直接退回
            （不送出，記成 error="rejected"），其餘照 x 選卡型。--admit-weight：requests（HackMD 的目標）、
            tokens（token goodput）、fair（每類退回同樣比例）。
  p2c       隨機挑兩台，選進行中請求較少的（Ray Serve 預設路由器的作法，但這裡的請求數是即時、準確的）
  prefix    Ray Serve 內建 PrefixCacheAffinityRouter 的預設行為（HackMD 1.3 的 Ray Serve Default 之一）：
            命中率 ≥ 10% → 前綴命中最長的那幾台，否則 → 記錄最少的那幾台；再選進行中請求最少的（Router.prefix_pick）
  hetero    第二階段（serving/policy.py）：LP 選卡型 + 2.3 跨卡型黏滯 + 2.1 跨池溢流 + 池內 token 級、前綴感知的 P2C
            + 2.4 token 預算閘門（滿了就在負載產生器裡排隊，不丟請求）；背景每 --poll 秒讀各 vLLM 的 /metrics
            （kv_usage、waiting、preemption）。--profile 給每個卡型的 prefill 速度、token 預算、α、KV 容量。
  lp、lp_admit 選好卡型後，同卡型內用 --intra 選一台：random（預設，docs/model.md 5.5）、rr、p2c、prefix（HackMD「同卡型
            之下一樣遍歷 Round-Robin 與 Ray Serve 各種內建設定」）。

--plan 是 analysis/fleet_plan.py 產生的 JSON（type_weight、x、classes）。
--backend TYPE=URL 可以重複，例如 --backend rtx5060=http://<5060 的位址>:30801 --backend rtx4090=http://<4090 的位址>:30801。

類別與到達：Poisson，平均 --rate req/s，類別依 plan["classes"]（in, out, weight，Azure conv trace 的組成）；
prompt 是每筆固定種子的亂數 token（沒有共同前綴）。
多輪對話（--sessions，HackMD 2.3）：session 以 rate / 平均輪數 的 Poisson 開始；一輪完成後隔 Exp(--think) 秒送下一輪
（閉迴路：使用者等到回答才問下一句，所以實際速率比名目低、而且越慢的策略收到的請求越少；報表的 rate_real 是實際送出的速率）。
先暖身 --preroll 秒（預設 60，大約一個對話的長度）讓進行中的對話數到穩態，暖身段的請求照送、不寫進結果。
第 k 輪的 prompt = 前面每輪的（使用者 token + vLLM 真的生成的回答）+ 這輪的使用者 token（每個 session 固定種子的亂數），
跟真的聊天一樣把上一輪的回答送回去，所以 vLLM 的前綴快取會命中上一輪的 prompt 與回答。
--duration 秒之後不再送新請求；再等最多 --grace 秒，還沒完成的取消，記成失敗（error="cancelled"）。

輸出（以 --out results/x.csv 為例）：
  x.csv          每筆請求一列（多了 backend、gpu_type 兩欄）
  x_metrics.csv  各 backend 的 /metrics 時間序列（backend 欄區分）
  x_meta.json    指令、策略、plan、backend（只記卡型與序號，不記位址）
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import random
import sys
import time
from collections import deque
from contextlib import AsyncExitStack
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent))
from fleet_metrics import ClientMetrics, private_address
from sweep import (METRICS, cache_config, get_json, get_metrics_text, make_connector, model_id,  # noqa: E402
                   one_request, parse_metrics, sample_metrics, utc_now)

sys.path.insert(0, str(Path(__file__).parents[1] / "analysis"))
sys.path.insert(0, str(Path(__file__).parents[1] / "serving"))
from policy import BLOCK, HeteroPolicy, TypeProfile, block_hashes, bucket_of  # noqa: E402

# hetero 的預設：prefill 速度 = 5060 c=1 時 3072 token / 272 ms，4090 約快 3.8 倍；預算 = KV token 的 75%（HackMD 2.3）；
# α = 64；KV 容量（token）= 叢集上 vLLM 的 num_gpu_blocks × block_size（執行時從 /metrics 讀到就蓋過）。
# HackMD 2.4 的預算要用第一階段找到的「甜蜜點」；1.1 量完前先用 KV 的 75%，量完用 --profile 換掉。
DEFAULT_PROFILE = {"rtx5060": (11300, 62208, 64.0, 82944), "rtx4090": (43000, 446640, 64.0, 595520)}

FIELDS = ["policy", "rate", "req_idx", "sched_s", "lag_s", "gate_s", "in_len", "out_len", "backend", "gpu_type",
          "ok", "ttft_s", "tpot_s", "e2e_s", "out_tokens", "start_ts", "error", "session", "turn", "route"]


class Router:
    def __init__(self, policy: str, types: list[str], plan: dict, rng: random.Random, intra="random",
                 rate: float | None = None, admit_weight="requests"):
        self.policy, self.types, self.rng, self.intra = policy, types, rng, intra
        self.inflight = [0] * len(types)
        self.rr = 0
        self.rr_type: dict[str, int] = {}
        self.by_type: dict[str, list[int]] = {}
        self.seen: list[set] = [set() for _ in types]  # prefix：每台記過的前綴塊（Ray 的 prefix tree；預設不淘汰）
        for k, g in enumerate(types):
            self.by_type.setdefault(g, []).append(k)
        missing = [g for g in self.by_type if g not in plan["type_weight"]]
        if missing:
            raise SystemExit(f"plan 沒有這些卡型：{missing}")
        self.w = [plan["type_weight"][g] for g in types]
        self.x = plan["x"]  # {type: {in_len(str): 比例}}
        self.grid = sorted({int(i) for g in self.x for i in self.x[g]})
        self.upper = plan.get("bucket_upper")  # 多輪對話的長度不在格點上：對到分桶（同 hetero）
        self.reject: dict[str, float] = {}
        have = {g: len(ks) for g, ks in self.by_type.items()}
        if "n" in plan and policy == "lp_admit" and have != plan["n"]:
            raise SystemExit(f"backend 的卡數 {have} 跟 plan 的 n {plan['n']} 不一樣（lp_admit 的 LP 用 plan 的 n）")
        if policy == "lp_admit":
            self.x, self.reject = admission_plan(plan, rate, admit_weight)

    def prefix_pick(self, ks: list[int], blocks: list[int], in_len: int) -> int:
        """Ray 2.60 PrefixCacheAffinityRouter 的預設（imbalanced_threshold = inf、match_rate_threshold = 0.1、
        do_eviction = False；ray/llm/_internal/serve/routing_policies/prefix_aware/prefix_aware_router.py）：
        命中率 ≥ 10% → 命中最長的那幾台，否則 → 記錄最少的那幾台；再選佇列最短的；選定後把 prompt 記進那台。
        ponytail: Ray 是字元級的 prefix tree，這裡用 16 token 一塊；佇列長度用即時的進行中請求數。"""
        def match(k):
            n = 0
            for h in blocks:
                if h not in self.seen[k]:
                    break
                n += 1
            return n * BLOCK
        m = {k: match(k) for k in ks}
        best = max(m.values())
        if in_len and best / in_len >= 0.1:
            cands = [k for k in ks if m[k] == best]
        else:
            least = min(len(self.seen[k]) for k in ks)
            cands = [k for k in ks if len(self.seen[k]) == least]
        q = min(self.inflight[k] for k in cands)
        k = self.rng.choice([k for k in cands if self.inflight[k] == q])
        self.seen[k].update(blocks)
        return k

    def within(self, g: str, blocks: list[int] | None = None, in_len: int = 0) -> int:
        """同卡型內選一台（--intra）。"""
        ks = self.by_type[g]
        if self.intra == "prefix":
            return self.prefix_pick(ks, blocks or [], in_len)
        if self.intra == "rr":
            k = self.rr_type.get(g, 0)
            self.rr_type[g] = k + 1
            return ks[k % len(ks)]
        if self.intra == "p2c" and len(ks) > 1:
            a, b = self.rng.sample(ks, 2)
            return self.rng.choice((a, b)) if self.inflight[a] == self.inflight[b] else \
                (a if self.inflight[a] < self.inflight[b] else b)
        return self.rng.choice(ks)

    def pick(self, in_len: int, blocks: list[int] | None = None) -> int | None:
        """回傳 backend 的編號；None = 退回（只有 lp_admit）。"""
        if self.policy == "rr":
            k = self.rr % len(self.types)
            self.rr += 1
            return k
        if self.policy == "weighted":
            return self.rng.choices(range(len(self.types)), self.w)[0]
        if self.policy in ("lp", "lp_admit"):
            b = str(bucket_of(in_len, self.grid, self.upper))
            if self.rng.random() < self.reject.get(b, 0.0):
                return None
            gs = list(self.by_type)
            probs = [self.x[g][b] for g in gs]
            return self.within(self.rng.choices(gs, probs)[0], blocks, in_len)
        if self.policy == "prefix":
            return self.prefix_pick(list(range(len(self.types))), blocks or [], in_len)
        if self.policy == "p2c":
            a, b = self.rng.sample(range(len(self.types)), 2)
            if self.inflight[a] == self.inflight[b]:
                return self.rng.choice((a, b))
            return a if self.inflight[a] < self.inflight[b] else b
        raise ValueError(self.policy)


def admission_plan(plan: dict, rate: float, weight: str) -> tuple[dict, dict]:
    """在這個總速率下解含退回的 LP（HackMD 12/06 第 1.2 節）。回傳 (x, reject)，格式同 plan["x"]。"""
    import numpy as np
    import upper_bound as U
    if "cap" not in plan:
        raise SystemExit("lp_admit 要用 analysis/fleet_plan.py --capacity 產生的 plan（要有 cap、p、n）")
    types, grid = list(plan["cap"]), plan["in_grid"]
    cap = np.array([[plan["cap"][g][str(b)] for b in grid] for g in types])
    n = [plan["n"][g] for g in types]
    lam = rate * np.array(plan["p"])
    if weight == "fair":
        x, rej = U.fair_admission(cap, n, lam)
    else:
        tokens = None
        if weight == "tokens":  # 每類的平均 token 數（輸入 + 輸出）
            tok = {b: [0.0, 0.0] for b in grid}
            for i, o, w in plan["classes"]:
                tok[i][0] += w * (i + o)
                tok[i][1] += w
            tokens = [tok[b][0] / tok[b][1] for b in grid]
        x, rej = U.solve_admission(cap, n, lam, tokens)
    xs = {g: {str(b): float(x[k, j]) for j, b in enumerate(grid)} for k, g in enumerate(types)}
    # 沒被退回的部分重新正規化成「送出的請求怎麼分」
    for j, b in enumerate(grid):
        s = sum(xs[g][str(b)] for g in types)
        for g in types:
            xs[g][str(b)] = xs[g][str(b)] / s if s > 0 else 1.0 / len(types)
    return xs, {str(b): float(rej[j]) for j, b in enumerate(grid)}


def poisson(rate, classes, duration, rng):
    out, t = [], rng.expovariate(rate)
    weights = [w for _, _, w in classes]
    while t < duration:
        i, o, _ = rng.choices(classes, weights)[0]
        out.append((t, i, o))
        t += rng.expovariate(rate)
    return out


def session_starts(rate, sessions, duration, rng, pre=0.0):
    """多輪對話：session 在 [−pre, duration) 以 rate / 平均輪數 的 Poisson 開始（名目的總請求速率 = rate）。
    session 的順序依種子打亂、用完從頭再用（再用時 token 串不同，不會假的命中快取）。"""
    order = list(range(len(sessions)))
    rng.shuffle(order)
    lam = rate / (sum(len(s) for s in sessions) / len(sessions))
    out, t = [], -pre + rng.expovariate(lam)
    while t < duration:
        out.append((t, sessions[order[len(out) % len(order)]]))
        t += rng.expovariate(lam)
    return out


async def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", action="append", required=True, help="TYPE=URL，可重複")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--policy", required=True, choices=["rr", "weighted", "lp", "lp_admit", "p2c", "prefix", "hetero"])
    ap.add_argument("--intra", default="random", choices=["random", "rr", "p2c", "prefix"], help="lp、lp_admit 的同卡型選法")
    ap.add_argument("--admit-weight", default="requests", choices=["requests", "tokens", "fair"])
    ap.add_argument("--profile", help="hetero：TYPE=prefill_tps:budget_tokens[:alpha[:kv_tokens]],...（預設見 DEFAULT_PROFILE）")
    ap.add_argument("--deadline", type=float, help="hetero：溢流的截止時間檢查（秒，通常 = SLO 的 TTFT）")
    ap.add_argument("--hi", type=float, default=0.8)
    ap.add_argument("--lo", type=float, default=0.4)
    ap.add_argument("--no-spill", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-sticky", action="store_true", help="hetero：關掉 2.3 情境 B（跨卡型黏滯）")
    ap.add_argument("--no-prefix", action="store_true", help="hetero：不看前綴（2.3 情境 A、B 都關）")
    ap.add_argument("--poll", type=float, default=0.5, help="hetero：讀 /metrics 的間隔秒數（2.1/2.3/2.4 用）")
    ap.add_argument("--sessions", help="多輪對話的長度序列（analysis/sharegpt_sessions.py 產生）；沒給 = Poisson 單輪")
    ap.add_argument("--think", type=float, default=5.0, help="多輪對話：上一輪完成到下一輪送出的平均秒數（指數分布）")
    ap.add_argument("--preroll", type=float, default=60.0, help="多輪對話：量測前先跑幾秒（請求照送、不記錄）")
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--grace", type=float, default=60)
    ap.add_argument("--metrics-interval", type=float, default=2.0)
    ap.add_argument("--metrics-host", type=private_address,
                    help="Optional private IPv4 address for client metrics on port 9408")
    ap.add_argument("--vocab-hi", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0, help="到達與類別用這個種子；各策略用同一個，請求序列就相同")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    types, urls = zip(*(b.split("=", 1) for b in args.backend))
    plan = json.loads(Path(args.plan).read_text())
    classes = [tuple(c) for c in plan["classes"]]
    sessions = json.loads(Path(args.sessions).read_text())["sessions"] if args.sessions else None
    if sessions:
        starts = session_starts(args.rate, sessions, args.duration, random.Random(args.seed), args.preroll)
        arrivals = []
    else:
        arrivals = poisson(args.rate, classes, args.duration, random.Random(args.seed))
    router = Router(args.policy, list(types), plan, random.Random(args.seed + 1), args.intra, args.rate,
                    args.admit_weight)
    # 要看前綴的策略才算 block 雜湊
    need_blocks = args.policy == "prefix" or args.intra == "prefix" or (args.policy == "hetero" and not args.no_prefix)
    hp = None
    if args.policy == "hetero":
        prof = dict(DEFAULT_PROFILE)
        if args.profile:
            prof.update({k: tuple(float(x) for x in v.split(":")) for k, v in (s.split("=") for s in args.profile.split(","))})
        grid = sorted({int(i) for g in plan["x"] for i in plan["x"][g]})
        out_w = {b: [0.0, 0.0] for b in grid}
        for i, o, w in classes:
            b = min(grid, key=lambda v: abs(i - v))
            out_w[b][0] += w * o
            out_w[b][1] += w
        hp = HeteroPolicy(plan["x"], grid, {g: TypeProfile(*prof[g]) for g in set(types)},
                          {b: s / n for b, (s, n) in out_w.items() if n}, hi=args.hi, lo=args.lo,
                          deadline=args.deadline, spill=not args.no_spill, gate=not args.no_gate,
                          rng=random.Random(args.seed + 3), upper=plan.get("bucket_upper"), sticky=not args.no_sticky)
        hp.set_replicas({str(k): g for k, g in enumerate(types)})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out.with_name(out.stem + "_meta.json")
    async with aiohttp.ClientSession(connector=make_connector()) as session, AsyncExitStack() as cleanup:
        metrics = None
        if args.metrics_host:
            name = args.policy
            if name in ("lp", "lp_admit") and args.intra != "random":
                name += "_" + args.intra
            if args.policy == "lp_admit" and args.admit_weight != "requests":
                name += "_tok" if args.admit_weight == "tokens" else "_fair"
            if args.policy == "hetero":
                for feature in ("spill", "gate", "sticky", "prefix"):
                    if getattr(args, "no_" + feature):
                        name += "_no" + feature
            metrics = ClientMetrics(name)
            await metrics.serve(args.metrics_host, cleanup)
        models = [await model_id(session, u) for u in urls]
        if len(set(models)) != 1:
            raise SystemExit(f"backend 的模型不一樣：{models}")
        model = models[0]
        meta = dict(date_utc_start=utc_now(), policy=args.policy, intra=args.intra, admit_weight=args.admit_weight,
                    reject=router.reject, rate=args.rate, duration=args.duration,
                    hetero=None if hp is None else dict(hi=args.hi, lo=args.lo, deadline=args.deadline,
                                                        spill=not args.no_spill, gate=not args.no_gate,
                                                        sticky=not args.no_sticky, prefix=not args.no_prefix,
                                                        poll=args.poll, profile={g: vars(p) for g, p in hp.prof.items()}),
                    sessions=None if not sessions else dict(file=args.sessions, think=args.think, preroll=args.preroll,
                                                            n_started=len(starts)),
                    grace=args.grace, seed=args.seed, backends=[f"{k}:{g}" for k, g in enumerate(types)],
                    plan=plan, model=model, n_requests=None if sessions else len(arrivals),
                    python=platform.python_version())
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"policy={args.policy} rate={args.rate} n={len(starts) if sessions else len(arrivals)}"
              f"{' sessions' if sessions else ''} backends={list(types)}", flush=True)
        for u in urls:  # 暖機
            await one_request(session, u, model, 32, 8, args.vocab_hi, 60)
        if hp:  # 各台的 KV 容量（vllm:cache_config_info 的 num_gpu_blocks × block_size）
            for k, u in enumerate(urls):
                cc = cache_config(await get_metrics_text(session, u))
                if cc.get("num_gpu_blocks") and cc.get("block_size"):
                    hp.kv_cap[str(k)] = float(cc["num_gpu_blocks"]) * float(cc["block_size"])
            meta["hetero"]["kv_cap"] = dict(hp.kv_cap)

        stop = asyncio.Event()
        samplers = [asyncio.create_task(sample_metrics(session, u, args.metrics_interval, stop)) for u in urls]

        async def poll():  # HackMD 2.4 第 3 點：路由器背景輪詢 /metrics（kv_usage、waiting、preemption）
            while not stop.is_set():
                for k, u in enumerate(urls):
                    m = parse_metrics(await get_metrics_text(session, u))
                    if m:  # 讀不到就沿用上一次
                        hp.observe_metrics(str(k), m.get("vllm:kv_cache_usage_perc"),
                                           m.get("vllm:num_preemptions_total", 0.0), m.get("vllm:num_requests_waiting", 0.0))
                try:
                    await asyncio.wait_for(stop.wait(), args.poll)
                except asyncio.TimeoutError:
                    pass
        poller = asyncio.create_task(poll()) if hp else None
        f = open(out, "w", newline="")
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        pre = args.preroll if sessions else 0.0  # 量測從 t0 開始；多輪對話先暖身 pre 秒
        t0 = time.perf_counter() + pre
        if metrics:
            metrics.started = t0
        meta["t0_epoch"] = time.time() + pre
        salt = Path(args.out).stem  # prompt 內容每次 run 不同（同速率的各策略共用種子，不能吃到前一次 run 留下的快取）
        pending: dict[int, dict] = {}
        n_written = [0]

        freed = asyncio.Condition()
        gate_q: dict[str, deque] = {}  # 每個主卡型一條先到先服務的等待隊伍（長請求不會一直被短請求插隊）
        n_gated = [0]

        async def pick_hetero(k, in_len, blocks):
            g = hp.primary(in_len)  # 每筆只抽一次主卡型
            q = gate_q.setdefault(g, deque())
            async with freed:
                q.append(k)
                waited = False
                try:
                    while True:  # 2.4：輪到自己而且有卡收才走
                        if q[0] == k:
                            before = dict(hp.stats)
                            if (r := hp.choose(in_len, g, blocks)) is not None:
                                break
                        waited = True
                        await freed.wait()
                    hp.on_routed(k, r, in_len, blocks=blocks)
                    # 這筆的決定（2.3 B 的 sticky / migrate、2.1 的 spill；可能同時有 migrate 與 spill）
                    route = "+".join(x for x in ("sticky", "migrate", "spill") if hp.stats[x] > before[x])
                    return int(r), route
                finally:
                    q.remove(k)  # 被取消時也要離開隊伍
                    n_gated[0] += waited
                    freed.notify_all()  # 換下一個試

        async def send(k, t, in_len, out_len, prompt, sess=-1, turn=-1, out_ids=None):
            lag = time.perf_counter() - (t0 + t)
            rec = t >= 0  # 多輪對話暖身段（t < 0）的請求：照送、不記錄
            # 先登記：在閘門等的時候被取消（超過 duration + grace），也會記成 cancelled，不會從結果裡消失
            row = dict(policy=args.policy, rate=args.rate, req_idx=k, sched_s=round(t, 6),
                       lag_s=round(lag, 6), gate_s=0.0, in_len=in_len, out_len=out_len, backend=-1,
                       gpu_type="gate", start_ts=time.time(), session=sess, turn=turn)
            if rec:
                pending[k] = row
            blocks = block_hashes(prompt) if need_blocks else None
            b, route = await pick_hetero(k, in_len, blocks) if hp else (router.pick(in_len, blocks), "")
            gate_wait = time.perf_counter() - (t0 + t) - lag
            row.update(gate_s=round(gate_wait, 6), backend=-1 if b is None else b, route=route,
                       gpu_type="rejected" if b is None else types[b])
            if b is None:  # lp_admit 退回：不送出（等於 HTTP 429）
                if rec:
                    del pending[k]
                    writer.writerow({**row, "ok": 0, "error": "rejected"})
                    n_written[0] += 1
                return
            if metrics and rec:
                bucket = bucket_of(in_len, router.grid, router.upper)
                metrics.record(metrics.routes, bucket, types[b])
            router.inflight[b] += 1
            try:
                res = await one_request(session, urls[b], model, in_len, out_len, args.vocab_hi, 3600, prompt, out_ids)
                if hp:  # 在路由器排隊的時間算進 TTFT 與 E2E（使用者看到的延遲）；start_ts 用到達的時間
                    res = {**res, "start_ts": row["start_ts"]}
                    if res.get("ok"):
                        res.update(ttft_s=res["ttft_s"] + gate_wait, e2e_s=res["e2e_s"] + gate_wait)
            finally:
                router.inflight[b] -= 1
                if hp:
                    async with freed:
                        hp.on_done(k)
                        freed.notify_all()
            if rec:
                del pending[k]
                if metrics and res.get("ok"):
                    metrics.record(metrics.completions, bucket, res["ttft_s"], res["tpot_s"])
                writer.writerow({**row, **res})
                n_written[0] += 1

        async def fire(k, t, in_len, out_len):
            await asyncio.sleep(max(0.0, t0 + t - time.perf_counter()))
            rng = random.Random(f"{salt}-{k}")
            await send(k, t, in_len, out_len, [rng.randint(1000, args.vocab_hi) for _ in range(in_len)])

        n_ids = [0]

        async def converse(si, t, turns):
            rng = random.Random(f"{args.seed}-session-{si}")  # 思考時間：各策略相同
            tok = random.Random(f"{salt}-session-{si}")  # prompt 內容：每次 run 不同
            await asyncio.sleep(max(0.0, t0 + t - time.perf_counter()))
            hist: list[int] = []  # 到目前為止的對話：前面每輪的使用者 token + vLLM 真的生成的回答
            for j, (u, a) in enumerate(turns):
                k = n_ids[0]
                n_ids[0] += 1
                prompt = hist + [tok.randint(1000, args.vocab_hi) for _ in range(u)]
                out_ids: list[int] = []
                await send(k, t, len(prompt), a, prompt, si, j, out_ids)
                # 失敗或被退回時沒有回答：用亂數補（長度照 ShareGPT），對話照樣往下
                hist = prompt + (out_ids if len(out_ids) == a else [tok.randint(1000, args.vocab_hi) for _ in range(a)])
                t = time.perf_counter() - t0 + rng.expovariate(1 / args.think)
                if t >= args.duration:
                    break
                await asyncio.sleep(max(0.0, t0 + t - time.perf_counter()))

        tasks = ([asyncio.create_task(converse(si, t, turns)) for si, (t, turns) in enumerate(starts)] if sessions else
                 [asyncio.create_task(fire(k, *a)) for k, a in enumerate(arrivals)])
        done, rest = await asyncio.wait(tasks, timeout=pre + args.duration + args.grace)
        for tk in rest:
            tk.cancel()
        await asyncio.gather(*rest, return_exceptions=True)
        for row in pending.values():  # 送出了但被取消的
            writer.writerow({**row, "ok": 0, "error": "cancelled"})
        # 到最後都還沒送出的（正常是 0；多輪對話沒有固定的總數）
        n_unsent = None if sessions else len(arrivals) - n_written[0] - len(pending)
        f.close()
        stop.set()
        samples = [await s for s in samplers]
        if poller:
            await poller
        meta.update(date_utc_end=utc_now(), n_cancelled=len(pending), n_unsent=n_unsent,
                    hetero_stats=None if hp is None else {**hp.stats, "gated_requests": n_gated[0]})
        with open(out.with_name(out.stem + "_metrics.csv"), "w", newline="") as mf:
            mw = csv.DictWriter(mf, fieldnames=["backend", "t", *METRICS], restval="")
            mw.writeheader()
            for k, ss in enumerate(samples):
                mw.writerows({"backend": k, **s} for s in ss)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"done → {out}（取消 {meta['n_cancelled']} 筆）", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
