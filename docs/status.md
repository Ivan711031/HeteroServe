# Status: HackMD 12/06 plan mapped to the repo (updated 2026-12-20)

Follows the order of the HackMD "12/06 notes: implementation and experiment plan" (last modified 2026-12-06; checked item by item against the code on 2026-12-10).
✅ done, 🟡 partly done, ⏳ running or queued on the cluster, ⬜ not done, ⛔ blocked by hardware.
Numbers come only from measurements on the cluster; the local emulator (`serving/fake_vllm.py`) only checks code. Every experiment, with its criteria fixed before measuring, is in `docs/research_log.md`.

## Where we are

- **Stage 1** is measured: capacity $C$ on both GPU types (twice, 15/16 cells identical), LP plans for all four HackMD configurations, and the 1.3 comparison on configurations **4/1**, **6/3** and **10/1** (in place of 12/1). With 3 seeds the LP split beats the best class-unaware policy under Strict by **1.50× on 4/1, 2.00× on 6/3 and 1.19× on 10/1**. 6/3 is measured too (1.3 and S3); 12/1 and 12/3 need 12 5060s (10 exist; two are powered off), so S3 ran on 10/1 in place of 12/1 (pre-registered): with that deviation S3 passes on all three configurations, as registered it stays undecided.
- **Stage 2** code is complete; on the cluster 2a (single-turn) and 2b (multi-turn ShareGPT) ran on 4/1. 2a was repeated with 3 seeds near capacity (2026-12-16): spill and gate cannot be told apart, and no policy passes exactly 1.0× on every seed. 2a on 6/3 with 3 seeds (2026-12-18): every policy passes 1.0× on all seeds, spill is almost unused and adds nothing, the gate lowers the SLO-meeting rate above Λ_max. 2b on 6/3 (2026-12-20) gives the same goodput pattern as on 4/1; P23-1 fails again, P23-3 holds again, and P23-2 holds with 3 seeds on 4/1 (staying helps once the single 4090 queues) but is moot on 6/3 (the router almost never stays).
- **S3** (`docs/model.md` 10.3, not in HackMD): lp / weighted under Strict = 1.95 on 4/1, 1.21 on 6/3 (no margin), 1.95 on 10/1. 10/1 replaced 12/1 and 12/3 was not run (deviation fixed before measuring), so S3 **passes with the deviation** and is **undecided as registered**.
- **HAMi slicing**: P5–P7 done (memory isolation only); P8 blocked.

## Stage 1: static linear-programming traffic split

| HackMD | Status | Result / where |
|---|---|---|
| Prerequisite: throughput ν | ✅ 2026-11-25 | Both GPU types, 15 classes, measured to saturation (`results/profiling/20261125t12*`). 4090 / 5060 = 3.4–4.1×, flat in length. |
| 1.1 Single-GPU capacity under the SLO $C_{g,i}$ (B1–B4, Strict / Relaxed) | ✅ 2026-12-14, replicated 12-15 | `profiling/capacity.py` (`MODE=capacity scripts/profile_incluster.sh`). Strict / Relaxed req/s: 5060 B1 20.6 / 21.7, B2 7.27 / 7.65, B3 3.56 / 3.94, B4 0.619 / 2.31; 4090 B1 84.2 / 84.2, B2 26.1 / 26.1, B3 14.5 / 14.5, B4 9.84 / 10.9. Pre-registered verdicts: T4 passes (twin), S1 fails, S1b and S2 hold. Runs: `results/profiling/20261214t121421z-capacity-rtx5060`, `20261214t114619z-capacity-rtx4090` (used by all fleet runs), replication `20261215t10*-capacity-*`. |
| 1.2 LP (no rejection) | ✅ | `analysis/upper_bound.solve`, `analysis/fleet_plan.py --capacity ... --slo strict` → `results/fleet/plan_{strict,relaxed}_*x5060_*x4090.json`. Order of comparative advantage 3072 > 256 > 1536 > 768 (not a single length threshold). Λ_max Strict: 12/1 77.7, 12/3 126.5, 6/3 95.2, 4/1 42.2 req/s. |
| 1.2 LP (with rejection) | ✅ | `upper_bound.solve_admission` (max accepted requests or tokens; a second LP picks the least-utilized optimal split, fix `c124c86`) and `fair_admission`. |
| 1.3 Baselines: RR, P2C, PrefixCacheAffinity, LP, LP + rejection (each LP variant × random / rr / p2c / prefix within a GPU type) | ✅ code | `profiling/fleet.py` policies `rr`, `p2c`, `prefix`, `lp`, `lp_admit` with `--intra`; names in `scripts/fleet_compare.sh`: `lp_rr`, `lp_p2c`, `lp_prefix`, `lp_admit_*`. |
| 1.3 configuration 4/1 (4 × 5060 + 1 × 4090) | ✅ 2026-12-14 | 11 policies × 0.5–1.5 × Λ_max (`results/fleet/20261214t154953z-fleet`, lp_admit* rerun `20261214t192001z-fleet`). Strict goodput: LP with rr / p2c / prefix inside a type **42.2** (1.0×), LP with random 33.7, rr / p2c / prefix **21.1**. Above Λ_max nothing passes; admission keeps 27–34 SLO-meeting req/s at 1.2× (10–17 without). One seed: the 2a 3-seed run shows that a pass at exactly 1.0× depends on the arrival sequence, so read 42.2 as "between 0.8× and 1.0×". |
| 1.3 configuration 6/3 (6 × 5060 + 3 × 4090) | ✅ 2026-12-16 (third attempt) | 11 policies × 0.5–1.5 × Λ_max (`results/fleet/20261216t040839z-fleet`). Strict goodput: LP with p2c / prefix inside a type **95.2** (1.0×), LP with random or rr inside a type 76.2, prefix **47.6**, rr and p2c fail at 0.5×. Above Λ_max admission keeps 45–104 SLO-meeting req/s at 1.2× (28–36 without). Earlier attempts were stopped by a node that could not start pods and by a node's unattended-upgrade (06:00–07:00 +08) crashing a vLLM. |
| 1.3 configuration 10/1 (in place of 12/1) | ✅ 2026-12-18 | 11 policies × 0.5–1.5 × Λ_max (`results/fleet/20261217t231603z-fleet`). Strict goodput: every LP variant **57.7** (0.8×); none passes 1.0× (with load-aware choice inside a type only B4 fails, 0.89–0.92: the single 4090 at its $C$ has no choice). prefix also 57.7 but collapses at 1.0× (11 vs 66–71 SLO-meeting req/s for LP); rr and p2c 36.0 (0.5×). Admission rejects only B4 at 1.2× and keeps 77–80 SLO-meeting req/s. |
| 10/1: lp_p2c vs prefix on a 0.05 grid (0.70–1.00 × Λ_max), 3 seeds | ✅ 2026-12-19 | `results/fleet/20261218t231605z-fleet`. Strict goodput lp_p2c **68.48 (0.95×)** vs prefix **57.67 (0.80×)** = **1.19** (bounds 1.12–1.25): L1 "LP ahead". lp_p2c fails 1.0× in 2 of 3 seeds, on B4 only. |
| 4/1 and 6/3: p2c and prefix with 3 seeds on a 0.05 grid (L1) | ✅ 2026-12-19 | `results/fleet/20261219t014802z-fleet` (4/1), `20261219t041636z-fleet` (6/3). Best class-unaware Strict goodput (prefix): 4/1 **25.31 (0.60×)**, 6/3 **47.61 (0.50×)**; p2c < 18.98 on 4/1 (seed-dependent, B4 just below 0.95), 42.85 on 6/3. LP / best baseline with 3 seeds: **4/1 1.50, 6/3 2.00, 10/1 1.19** (L1 "LP ahead" on all three). |
| 1.3 configurations 12/1 and 12/3 | ⛔ | Only ten 5060s were available. Both 1.3 and S3 ran on 10/1. Neither 12/1 nor 12/3 was measured. |
| 1.3 headline with 3 seeds | ✅ 2026-12-19/20 | The one-seed "LP doubles the best class-unaware policy" holds on 6/3 (2.00) but not on 4/1 (1.50: prefix passes up to 0.60×, lp_p2c only 0.9× across seeds); 10/1 1.19. See the L1 rows below. |
| 1.3 metrics: goodput, token goodput, SLO attainment, p50/p95/p99 | ✅ | `analysis/fleet_report.py <run> --hackmd 0.5,0.05` (Strict) / `1.5,0.1` (Relaxed); with several seeds a rate passes only if every seed passes. |

## Stage 2: extending the Ray Serve router

| HackMD | Status | Where |
|---|---|---|
| 2.0 Built-in routers | ✅ surveyed | Ray 2.60: `PowerOfTwoChoicesRequestRouter` (default), `PrefixCacheAffinityRouter`, `KVAwareRouter`, `CapacityQueueRouter` (experimental), `ConsistentHashRouter`, `RoundRobinRouter`. 2.2 and 2.3 scenario A already exist for homogeneous GPUs, so only the heterogeneous parts are new; the built-ins are baselines. |
| 2.1 Pool isolation + conditional cross-pool spillover | ✅ code, ✅ 4/1 | `serving/policy.py`: spill 5060 → 4090 when the 5060 pool > 80% and the 4090 pool < 40%; reverse backfill when the 4090 pool has a backlog, the 5060 pool < 40% and the target 5060's free KV (/metrics) fits the request; re-evaluated per request. Optional `--deadline`. |
| 2.2 Token-level P2C within a pool | ✅ code, ✅ 4/1 | Load = prefill tokens + α × requests. |
| 2.3 Scenario A (cache vs load in a pool) | ✅ code, ✅ 4/1 | Per-replica prefix LRU (16-token blocks, capacity = that GPU's KV tokens); P2C over the longest-prefix replica + one random, EffectiveLoad = prefill − $L_{\text{cached}}$ + α × requests. |
| 2.3 Scenario B (stay on the 5060 vs migrate to the 4090) | ✅ code, ✅ 4/1 | HackMD's $\text{Cost}_{\text{stay}}$ / $\text{Cost}_{\text{migrate}}$; stays only if kv_usage < 75% and free KV ≥ ΔL + expected output. Workload: ShareGPT (`scripts/fetch_sharegpt.sh` → `profiling/sharegpt_sessions.json`), `fleet.py --sessions`, closed loop (real rate `rate_real` falls when a policy slows down). |
| 2.4 Token budget gate (queue at the router) | ✅ code, ✅ 4/1 | `fleet.py --poll 0.5` reads `kv_cache_usage_perc` and preemptions from /metrics. Differences from HackMD: the budget defaults to 75% of KV (HackMD wants the stage-1 sweet spot, `--profile`); the Ray Serve version has no /metrics feedback because `LLMServer` does not report it in `record_routing_stats`. |
| Multiple routers (multiple ingress replicas) | ✅ code, ✅ simulation, ⬜ cluster | `policy.observe` merges replica snapshots with local deltas: replica choice becomes accurate, but the gate still over-admits (herding); a multi-router gate needs central coordination (`docs/router.md` 11.1). The cluster run needs new code (`fleet.py` has one router). |

One policy (`serving/policy.py`), two entry points: the load generator as router (`fleet.py --policy hetero`, used on the cluster) and Ray Serve's `serving/hetero_router.py` (end-to-end tested on local Ray Serve, `serving/test_hetero_router.py`; waits for cross-node networking, see Blockers).

### Stage 2 on the cluster (configuration 4/1)

| Run | Status | Result |
|---|---|---|
| 2a single-turn Azure: lp_p2c vs hetero, hetero_nospill, hetero_nogate | ✅ 2026-12-14 (one seed; superseded at 0.9–1.1× by the 3-seed run below) | Strict goodput 42.2 (lp_p2c, hetero_nospill) vs 33.7 (hetero, hetero_nogate). Below Λ_max hetero behaves like the LP split and adds nothing over lp_p2c. At 1.0× hetero and hetero_nospill differ by one spilled request but 0.79 vs 0.96 worst-bucket attainment: one seed cannot separate them. In overload the gate holds requests (median 7.4 s) and lowers the SLO-meeting rate; admission does better. |
| 2a with 3 seeds at 0.9 / 1.0 / 1.1 × Λ_max | ✅ 2026-12-16 | `results/fleet/20261215t193954z-fleet`. Spill (R1) and gate (R2) cannot be told apart with 3 seeds at any of the three loads. All four policies pass 0.9× and none passes 1.0×: one seed fails at 1.0× for every policy, because of its arrival sequence (the backlog starts at the same point in all four runs). With 3 seeds the Strict goodput of every policy is 37.96 (0.9×). |
| 2a on 6/3 with 3 seeds at 0.9 / 1.0 / 1.1 / 1.2 × Λ_max | ✅ 2026-12-18 | `results/fleet/20261218t024105z-fleet`. All four policies pass 0.9× and **1.0×** on all 3 seeds (Strict goodput 95.22), none 1.1×. R1 (spill): cannot be told apart at any load; spill almost unused (deadline check refuses the other pool). R2 (gate): apart only at 1.0× (hetero below hetero_nogate, by the rule "gate hurts"), but the gate held no request in 2 of those 3 runs and 1 separation in 16 is expected by chance. Above Λ_max the gate lowers the SLO-meeting rate. |
| 2b on 6/3 (one seed) and P23-2 with 3 seeds on 4/1 | ✅ 2026-12-20 | 2b on 6/3 (`results/fleet/20261219t231547z-fleet`): hetero variants, lp_p2c, lp_prefix **93.5 (0.8×)**, p2c and prefix 58.4 (0.5×), as on 4/1. P23-1 fails (sticky share 0.009 at 0.5×, 0.003 at 1.2×), P23-2 holds trivially (0.995, 1.031; hetero almost never stays), P23-3 holds. P23-2 with 3 seeds on 4/1 (`20261220t020248z-fleet`): **holds** at 1.0× (0.80, 0.97, 0.72) and 1.2× (0.07, 0.17, 0.05). |
| 2b multi-turn ShareGPT: 2.3 A and B | ✅ 2026-12-15 | Goodput 41.4 (0.8×) for hetero, hetero_noprefix, hetero_nosticky, lp_p2c, lp_prefix; 25.9 for p2c and prefix. P23-1 fails (sticky share 0.04 at 0.5×), P23-2 fails by a hair at 1.0× (1.102 vs ≤ 1.10; 0.33 at 1.2×), P23-3 holds (router LRU raises vLLM's prefix-cache hit rate at every load). |

## S3: lp vs speed-weighted (`docs/model.md` 10.3; not in HackMD)

| Configuration | Status | Result |
|---|---|---|
| 4/1 | ✅ 2026-12-15 | 0.3 × 1.1^k × Λ_max, k = 0..15, 3 seeds (`results/fleet/20261215t012728z-fleet`). Strict goodput lp 36.1 vs weighted 18.5 = **1.95** (criterion ≥ 1.2); Relaxed 39.7 = 39.7. |
| 6/3 | ✅ 2026-12-16 | Same grid and seeds (`results/fleet/20261216t072653z-fleet`). Strict goodput lp 81.5 vs weighted 67.3 = **1.21** (exactly two grid points apart, the smallest gap the criterion accepts); Relaxed 89.7 = 89.7. |
| 10/1 (in place of 12/1) | ✅ 2026-12-17 | Deviation fixed before measuring (`docs/research_log.md` 2026-12-16): 10/1 has 12/1's plan structure (the 4090 takes only B4). `results/fleet/20261216t232316z-fleet`: Strict goodput lp 61.7 vs weighted 31.7 = **1.95**; Relaxed 74.7 vs 67.9. |
| 12/1, 12/3 | ⛔ | Need 12 5060s (two of them are powered off). 12/3 has the same plan as 4/1 at three times the size, so it is not substituted. S3 as registered stays undecided (2 of 4, both passing); with the deviation (4/1, 6/3, 10/1) S3 **passes**. |

The 12/03 multi-GPU run (2 × 5060 + 1 × 4090, LP solved with ν, one run) that motivated S3 is a post-hoc recomputation, kept as the source of the hypothesis only: `results/fleet/20261203t063125z-fleet`, research_log 2026-12-03.

## HAMi GPU slicing (proposal and `docs/model.md` Section 7; not part of the HackMD plan)

One 4090 split into K = 3 vGPUs (`nvidia.com/gpumem-percentage: 33`, about 8106 MiB each, close to a 5060's 8151 MiB), one vLLM per slice. Predictions in `docs/model_v2_nu.md` 7.3; details fixed in research_log 2026-12-14 before measuring.

| Item | Status | Result / where |
|---|---|---|
| P5: KV lost to slicing | ✅ 2026-11-24, fails | 3 slices hold 285,456 KV tokens vs 595,520 for the whole card (**−52%**, ~4.26 GiB fixed per vLLM); formula off by +10.05% (threshold ±10%). `results/smoke/20261124T065931Z/` |
| P6: throughput loss (free mode) | ✅ 2026-12-14, passes | 3 slices together ÷ whole 4090: decode-heavy **0.778** (≤ 0.8), prefill-heavy **0.929** (≥ 0.878). |
| P7: isolation | ✅ 2026-12-14, fails | Victim TPOT p50 idle → loaded neighbours: free 4.04×, capped (`gpucores=33`) 4.03×; the cap is applied in the pod but changes neither latency nor throughput. |
| E1: is it CUDA graphs? | ✅ 2026-12-14, no | With `--enforce-eager` the cap still has almost no effect. Remaining suspect, untested: HAMi-core's utilization-feedback limiter. |
| P8: slicing with RR / P2C in the fleet | ⛔ | Needs 12 × 5060 plus sliced 4090s. |

One 4090, one run per condition. Conclusion: on this cluster HAMi slicing isolates memory capacity only. Rerun: `scripts/hami_p6_p7.sh`; verdicts: `analysis/estimate.py p6 / p7`; figures: `docs/figures/hami_p6_throughput.png`, `docs/figures/hami_p7_tpot.png` (`analysis/hami_figures.py`).

## Blockers

1. **Hardware** (checked 2026-12-17): 10 of 12 5060s usable (two powered off since 2026-12-03), so 12/1 as registered and P8 cannot run. Three 4090s are usable; a fourth shows Ready but its kubelet could not create pod directories (disk I/O error, 2026-12-15, not retested). Before trusting a "free" node, start a pod there with the real image and the real template. Nodes run unattended-upgrade between 06:00 and 07:00 (+08); a systemd reload during a run crashed a vLLM, so long runs must not span that window.
2. **Ray Serve across nodes**: node addresses are WireGuard in a star topology through AWS (135 ms between nodes) and pod IPs are unreachable across nodes (`research/env_check.md`). HackMD 1.3 asks for "the same Ray Serve deployment architecture"; substitute: `fleet.py` as the router (hostNetwork, physical IPs). Possible fix: Ray pods on hostNetwork with `--node-ip-address`; needs the administrator's OK.
3. **Ray Serve LLM stream batching** (only once Ray Serve is used): tokens go out every 50 ms, adding up to 50 ms to TTFT. Set `stream_batching_interval_ms` or `RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS` before measuring.
4. **SLO thresholds**: HackMD says the standard still needs confirming; every report computes both Strict and Relaxed, so no rerun is needed if it changes.

## How to run on the cluster

From the repo root on the cluster host; run `scripts/check_no_cluster_info.sh` before committing results.
GPU pods must come from `k8s/smoke/vllm-smoke.yaml.tmpl` (or a copy of its startup line): with the CUDA 12.9 image on the 4090's driver 550 it removes the container toolkit's `/etc/ld.so.conf.d/00-compat-*.conf`, without which CUDA fails with Error 804 (`research/env_check.md`).

```bash
# 1.1 (done): one vLLM pod per GPU type, load pod on the same node
TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
  CAPACITY_ARGS="--start 256=16,768=5.5,1536=2.2,3072=0.32" scripts/profile_incluster.sh
TARGET=vllm-smoke-4090 GPU=rtx4090 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
  CAPACITY_ARGS="--start 256=78,768=23,1536=11,3072=6.9" scripts/profile_incluster.sh

# 1.2 (done): plans for the four configurations; --nu only sets the speed ratio used by `weighted` (S3)
C=results/profiling/<5060>/capacity.json,results/profiling/<4090>/capacity.json
for n in 12:1 12:3 6:3 4:1; do a=${n%:*}; b=${n#*:}
  python analysis/fleet_plan.py --capacity $C --slo strict --n rtx5060=$a,rtx4090=$b \
    --nu results/profiling/20261125t120618z-sweep-rtx4090/nu_merged_both_gpus.txt --out results/fleet/plan_strict_${a}x5060_${b}x4090.json
done

# 1.3 per configuration (done: 4/1, 6/3): 11 policies × 5 loads, about 3.5 h
PLAN=results/fleet/plan_strict_6x5060_3x4090.json LOADS=0.5,0.8,1,1.2,1.5 \
  POLICIES=rr,p2c,prefix,lp,lp_rr,lp_p2c,lp_prefix,lp_admit,lp_admit_rr,lp_admit_p2c,lp_admit_prefix \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
python analysis/fleet_report.py results/fleet/<run> --hackmd 0.5,0.05   # Strict; Relaxed: --hackmd 1.5,0.1

# Stage 2a single turn (done on 4/1)
PLAN=... LOADS=0.5,0.8,1,1.2,1.5 POLICIES=lp_p2c,hetero,hetero_nospill,hetero_nogate HETERO_ARGS="--deadline 0.5" \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
# Stage 2b multi-turn ShareGPT (done on 4/1): re-solve the LP with ShareGPT's length mix, 60 s warm-up per run
python analysis/fleet_plan.py --capacity $C --slo strict --n rtx5060=4,rtx4090=1 \
  --sessions profiling/sharegpt_sessions.json --out results/fleet/plan_strict_sessions_4x5060_1x4090.json
PLAN=results/fleet/plan_strict_sessions_4x5060_1x4090.json SESSIONS=profiling/sharegpt_sessions.json THINK=5 \
  LOADS=0.5,0.8,1,1.2,1.5 POLICIES=p2c,prefix,lp_p2c,lp_prefix,hetero_noprefix,hetero_nosticky,hetero \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh

# S3 (done on 4/1, 6/3, 10/1): about 5.5 h per configuration
PLAN=... SEEDS=3 POLICIES=lp,weighted LOADS=$(python3 -c 'print(",".join(f"{0.3*1.1**k:.3f}" for k in range(16)))') \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
```

hetero's parameters default to `DEFAULT_PROFILE` in `profiling/fleet.py` (`HETERO_ARGS="--profile ..."` to override); KV capacity is read at run time from each vLLM's `/metrics`.
