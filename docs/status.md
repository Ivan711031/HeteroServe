# Status: HackMD 12/06 plan mapped to the repo (2026-12-10; HAMi slicing section added 2026-12-14)

Follows the order of the HackMD "12/06 notes: implementation and experiment plan". ✅ done, 🟡 code ready, needs to run on the cluster, ⬜ not done yet.
HackMD last modified 2026-12-06 22:36 (+08, checked 2026-12-10, not changed since); on 12-10 the code was checked against it item by item, filling in 2.3, the /metrics polling for 2.4,
the reverse backfill condition and the `ray.nodes()` GPU type for 2.1, and the PrefixCacheAffinityRouter baseline for 1.3; the experiment commands were changed to the combinations HackMD specifies (see below).
Numbers come only from measurements on the cluster; results from the local emulator (`serving/fake_vllm.py`) are used only to check the code, not as data.

## Stage 1: static linear-programming traffic split

| HackMD | Status | Where / how to run |
|---|---|---|
| 1.1 Single-GPU capacity under the SLO $C_{g,i}$ (B1–B4, Strict / Relaxed) | ✅ 2026-12-14, replicated 2026-12-15 (15/16 cells identical) | `profiling/capacity.py`: searches upward until it fails, then refines to within 5%; the two SLOs share the same set of measurements; p95 comes with a confidence interval; a growing backlog also counts as failing (`analysis/estimate.py` D18–D20). On the cluster: `MODE=capacity scripts/profile_incluster.sh` (commands below). Converges correctly on the local emulator. **Predictions published before measuring**: the vLLM step model calibrated on the 11/24 sweep (`docs/twin.md` Section 5); replaying the real 12/03 multi-GPU results, the median p95 error per bucket is about 1.2x, but verdicts within 10% of the SLO threshold are unreliable. **Measured 2026-12-14** (`results/profiling/20261214t121421z-capacity-rtx5060`, `20261214t114619z-capacity-rtx4090`; 39 + 29 runs, all valid, all 16 cells converged), Strict / Relaxed req/s: 5060 B1 20.6 / 21.7, B2 7.27 / 7.65, B3 3.56 / 3.94, B4 0.619 / 2.31; 4090 B1 84.2 / 84.2, B2 26.1 / 26.1, B3 14.5 / 14.5, B4 9.84 / 10.9. Verdicts: **T4 passes** (12/16 within 1.3×, control 10/16), **S1 fails** (Strict ratio 4.08, 3.59, 4.08, 15.9: B1→B2 drops 12%, as the twin predicted; r_B4/r_B1 = 3.9 ≥ 2.0), **S1b holds**, **S2 holds** (3.9 vs 1.21, 3.2×). Details: research_log.md 2026-12-14. |
| Prerequisite for 1.1: throughput ν | ✅ | Both GPU types, all 15 classes measured to saturation (`results/profiling/20261125t12*`). 4090 / 5060 = 3.4–4.1x, and it does **not** grow with length. |
| 1.2 LP (no rejection) | ✅ plans from measured $C$: `results/fleet/plan_{strict,relaxed}_*x5060_*x4090.json` (order 3072 > 256 > 1536 > 768, not a single threshold) | `analysis/upper_bound.solve`; `analysis/fleet_plan.py --capacity ... --slo strict` produces the routing plan from $C$, and records the order of comparative advantage and whether it is a single length threshold. |
| 1.2 LP (with rejection, three-way split) | ✅ | `upper_bound.solve_admission` (HackMD's objective: the number of accepted requests; or the number of tokens) and `fair_admission` (rejects the same fraction of every class, without sacrificing long requests). HackMD has doubts about rejection, so both are implemented as options. |
| 1.3 Baselines: RR, Ray Serve Default (P2C, PrefixCacheAffinityRouter), LP threshold, LP threshold + rejection; both LP variants "sweep RR and the Ray built-ins within a GPU type" | 🟡 | `profiling/fleet.py`: `rr`, `p2c`, `prefix` (following the defaults of Ray 2.60 `PrefixCacheAffinityRouter`: if the hit rate is ≥ 10%, send to the one with the longest match, otherwise send to the one with the fewest records, then pick the shortest queue), `lp` and `lp_admit`, with `--intra random / rr / p2c / prefix` within a GPU type. Names in `fleet_compare.sh`: `lp_rr`, `lp_p2c`, `lp_prefix`, `lp_admit_rr`, `lp_admit_p2c`, `lp_admit_prefix`. For the other Ray built-in routers see stage 2, 2.0. |
| 1.3 GPU-count configurations 1/12, 3/12, 3/6, 1/4 | 🟡 1/4 done 2026-12-14 | **1/4 (4 × 5060 + 1 × 4090) measured**, all 11 policies × 5 loads (`results/fleet/20261214t154953z-fleet`, lp_admit* rerun `20261214t192001z-fleet`). Strict goodput (req/s; Λ_max = 42.2): lp_rr / lp_p2c / lp_prefix and lp_admit_rr / _p2c / _prefix **42.2**, lp and lp_admit (random within a type) 33.7, rr / p2c / prefix **21.1**; Relaxed: all LP variants 42.2, p2c 33.7, rr / prefix 21.1. Above Λ_max nothing passes; with admission the SLO-meeting rate stays at 27–34 req/s (1.2×) and 17–26 (1.5×), versus 10–17 and < 1 without. 1/12 and 3/12 need 12 5060s (10 usable); 3/6 needs a third free 4090. Details: research_log.md 2026-12-14. |
| 1.3 Load 50 / 80 / 100 / 120 / 150 % | ✅ (1/4) | `LOADS=0.5,0.8,1,1.2,1.5 scripts/fleet_compare.sh` (rate = fraction × the LP's $\Lambda_{\max}$). |
| 1.3 Metrics: goodput, token goodput, SLO attainment, p50/p95/p99 | ✅ | `analysis/fleet_report.py --hackmd 0.5,0.05` (overall p50/p95/p99, per-bucket p95 and verdict; `rate_real` = the rate actually sent). |

**Existing multi-GPU results (12/03, 2 × 5060 + 1 × 4090, LP solved with ν, run only once) recomputed with HackMD's SLOs**:

| Policy | goodput rate, Strict (0.5 s / 50 ms) | Relaxed (1.5 s / 100 ms) |
|---|---|---|
| RR | 12 | 12 |
| weighted (weighted by speed) | 18 | 36 |
| P2C (live request count) | 18 | 36 |
| LP | **30** | 36 |

(Verdict per `estimate.py` D18: drop the first 30 seconds, p95, the backlog must not keep growing.)
Under Strict, weighted fails at 24 req/s only because of the **TTFT p95** of the 3072 bucket (0.547 s > 0.5 s; not TPOT).
The LP solved with ν sends all of 128, 512, 2048, 3072 to the 4090, and the 5060s take only 70% of 1024, so it simultaneously does two things, "long requests do not go to the slow GPU" and "each 5060 takes only one class, no mixing", which this data cannot separate.
In throughput the ratio between the two GPU types does not depend on length, but under the SLO it does: `docs/model.md` 10.2 explains it by "the slow GPU's unloaded latency approaches the deadline", and 10.3 states the predictions S1, S1b, S2, S3 made before measuring $C$.
**This is a recomputation after seeing the data, only a source of hypotheses; S3 has to be confirmed with a new experiment.**

## Stage 2: extending the Ray Serve router

| HackMD | Status | Where |
|---|---|---|
| 2.0 Built-in P2C and the other built-in routers | ✅ surveyed | Ray 2.60 built-ins: `PowerOfTwoChoicesRequestRouter` (default), `PrefixCacheAffinityRouter`, `KVAwareRouter` (ray.llm, NVIDIA Dynamo: KV overlap + token load, and it also broadcasts its choices to the other ingresses), `CapacityQueueRouter` (experimental, a centralized capacity queue), `ConsistentHashRouter`, `RoundRobinRouter`. **2.2 and 2.3 scenario A are already built in for homogeneous GPUs**, so we only build the parts that exist only with heterogeneous GPUs, and use the built-ins as baselines. |
| 2.1 Pool isolation + conditional cross-pool spillover | ✅ code, 🟡 experiment | `serving/policy.py`: forward spillover = 5060 pool > 80% and 4090 pool < 40%; reverse backfill = 4090 pool has a backlog (> 80% or vLLM has waiting requests) and 5060 pool < 40%, **and the target 5060's live free KV (/metrics) can fit this request**; the condition is re-evaluated for every request, and isolation is restored immediately when it no longer holds (hysteresis removed on 12-10). GPU type: replica metadata, or `type_resource` mapping the custom resources from `ray.nodes()` to `node_id` (HackMD's approach). Optional deadline check (`--deadline`, not in HackMD, off by default). |
| 2.2 Token-level P2C within a same-GPU-type pool | ✅ code, 🟡 experiment | `serving/policy.py`, HackMD's Load = prefill tokens + α × number of requests. |
| 2.3 Scenario A (same pool: cache vs load) | ✅ code, 🟡 experiment | `serving/policy.py`: one prefix LRU per replica (blocks of 16 tokens, chained hashes, capacity = that GPU's number of KV tokens, large for the 4090 and small for the 5060), written on `on_routed`; the two P2C candidates = the replica with the longest cached prefix + one other at random, compared by EffectiveLoad = prefill − $L_{\text{cached}}$ + α × number of requests. |
| 2.3 Scenario B (stay on the 5060 vs move to the 4090) | ✅ code, 🟡 experiment | `serving/policy.py`: HackMD's $\text{Cost}_{\text{stay}}$ / $\text{Cost}_{\text{migrate}}$; it stays only if kv_usage < 75% and free KV ≥ ΔL + estimated output; after migrating once the 4090 has the cache, so later turns stay on the 4090 (HackMD: "later turns switch over to the 4090 pool"). Workload: ShareGPT (`ShareGPT_Vicuna_unfiltered` as listed in HackMD, `scripts/fetch_sharegpt.sh` verifies the sha256) → `profiling/sharegpt_sessions.json` (3000 conversations, 4.6 turns on average, `analysis/sharegpt_sessions.py`); `fleet.py --sessions`: the next turn carries the answer vLLM actually generated, so the prefix cache hits as in a real chat; closed loop (waits for the answer before asking the next question), so the actual rate is lower than the nominal one and the slower the policy, the fewer requests it receives (`rate_real` in the report); 60 seconds of warm-up before measuring. |
| 2.4 Token budget gate (no rejection, queue at the router) | ✅ code, 🟡 experiment | `serving/policy.py`; `fleet.py` waits for completions with asyncio; the Ray Serve version waits for a completion event (at most 50 ms) and then returns an empty list so that Ray retries. **Background polling of /metrics** (`fleet.py --poll 0.5`): the gate also looks at `kv_cache_usage_perc` (does not admit at ≥ 75% or when the free KV cannot fit the request); `num_preemptions_total` increases → that GPU type's budget × 0.9. **Differences from HackMD**: (1) the budget defaults to 75% of KV, whereas HackMD wants the "sweet spot" from stage 1, to be swapped in with `--profile` after 1.1 is measured; (2) the Ray version needs the replica to report kv_usage and similar values in `record_routing_stats`, and Ray Serve LLM's `LLMServer` does not report them (it returns a KV events endpoint), so the Ray version currently has no /metrics feedback and uses only the router's own in-flight estimate (the Ray version is blocked on the cross-node network anyway, see below). |
| State with multiple routers (multiple ingress replicas) | ✅ code, ✅ simulation, ⬜ cluster | The counters in HackMD 2.2 / 2.4 are per router, so with multiple routers each one sees only what it sent itself. `policy.observe` adds the router's own changes since the snapshot to the snapshot reported by the replica: the estimate of **which replica to pick** becomes accurate, but simulation shows that the **gate** still over-admits (herding), so a multi-router gate needs central coordination (`docs/router.md` 11.1). |

The same policy (`serving/policy.py`) has two entry points: the load generator acting as the router (`fleet.py --policy hetero`, which can run on the cluster now),
and Ray Serve's `serving/hetero_router.py` (to be used once Ray's cross-node networking is fixed). The latter has an end-to-end check on local Ray Serve (`serving/test_hetero_router.py`).

## HAMi GPU slicing (proposal and `docs/model.md` Section 7; not part of the HackMD plan)

One 4090 split into K = 3 vGPUs with HAMi (`nvidia.com/gpumem-percentage: 33`, about 8106 MiB each, close to a 5060's 8151 MiB), one vLLM per slice. Predictions are in `docs/model_v2_nu.md` 7.3, fixed before data; details left open were fixed in `docs/research_log.md` 2026-12-14 before measuring.

| Item | Status | Result / where |
|---|---|---|
| P5: KV lost to slicing | ✅ 2026-11-24 | 3 slices hold 285,456 KV tokens vs 595,520 for the whole card (**−52%**, a fixed ~4.26 GiB per vLLM paid 3 times); the pre-registered formula missed by +10.05% (threshold ±10%) → fails, measured value used. `results/smoke/20261124T065931Z/` |
| P6: throughput loss (free mode) | ✅ 2026-12-14, **passes** | Saturated completion rate of 3 slices loaded together ÷ whole 4090: decode-heavy (128, 1024) **0.778** (≤ 0.8), prefill-heavy (3072, 64) **0.929** (≥ 0.878); no slice beats the whole card (A4 holds). Close to threshold on the decode side (0.798 with a common window, descriptive). `results/profiling/20261214t0{73124,74500,8013*,8170*}z-*` |
| P7: isolation | ✅ 2026-12-14, **fails** | Victim slice TPOT p50, neighbours idle → fully loaded: free 4.20 → 16.98 ms (**4.04×**, prediction ≥ 1.5 ✓); capped (`gpucores=33`) 4.20 → 16.92 ms (**4.03×**, prediction ≤ 1.2 ✗), and capped is not slower than free when idle (✗). The limit is applied in the pod (`CUDA_DEVICE_SM_LIMIT=33`, `libvgpu.so`) but changes neither latency nor throughput (capped P6, descriptive: 0.781 / 0.930). `results/profiling/20261214t08*-sweep-*`, `20261214t09*` |
| Why `gpucores` has no effect | ✅ 2026-12-14, CUDA graphs ruled out | Exploratory P7 with `--enforce-eager` (no CUDA graphs), both modes: free 5.45 → 17.69 ms (3.25×), capped 5.76 → 17.66 ms (3.07×); neighbour completion rate free 3.24 / 3.23, capped 3.18 / 3.19 req/s. E1 (pre-registered) does **not** hold: `gpucores=33` still has almost no effect without graphs. Next suspect: HAMi-core's limiter itself (utilization-feedback based, may not throttle one process saturating its own share); not tested. Details: research_log.md 2026-12-14. |
| P8: effect of slicing on round-robin / P2C in the fleet | ⬜ | Needs 12 × 5060 plus sliced 4090s. |

Single run per condition, one 4090. Conclusion: on this cluster HAMi slicing isolates memory capacity only; compute and latency are shared.
Figures: `docs/figures/hami_p6_throughput.png`, `docs/figures/hami_p7_tpot.png` (`analysis/hami_figures.py`). Rerun: `scripts/hami_p6_p7.sh`; verdicts: `analysis/estimate.py p6 / p7`.
The 12-14 run used the driver now in `scripts/hami_p6_p7.sh` (run on the cluster host with `nohup` so it does not depend on a laptop; it now also passes `--start-at` to the P6 load generators); capped P6 is descriptive only because its load pods started 18–46 s apart (slow `pip install` in the pods).

## Stage 2 on the cluster (4/1, 2026-12-14/15)

| Item | Status | Result |
|---|---|---|
| 2a single-turn: lp_p2c vs hetero, hetero_nospill, hetero_nogate | ✅ | Goodput 42.2 (lp_p2c, hetero_nospill) vs 33.7 (hetero, hetero_nogate) under Strict; at 1.0× one seed cannot separate them (hetero and hetero_nospill differ by one spilled request). In overload the gate holds requests (median 7.4 s) and lowers the SLO-meeting rate. |
| 2b multi-turn (ShareGPT): 2.3 A and B | ✅ | Goodput 41.4 for all LP and hetero variants, 25.9 for p2c and prefix. P23-1 fails (sticky share 0.04 at 0.5×), P23-2 fails by a hair at 1.0× (1.102 vs ≤ 1.10; 0.33 at 1.2×), P23-3 holds (router LRU raises vLLM's prefix-cache hit rate at every load). |

Details: `docs/research_log.md` 2026-12-14 / 12-15.

## Blockers

1. **Ray Serve across nodes**: node addresses are WireGuard, in a star topology routed through AWS (135 ms between nodes), and pod IPs are unreachable across nodes (`research/env_check.md`).
   HackMD 1.3 requires "the same Ray Serve deployment architecture", and stage 2 is entirely inside Ray Serve. Current substitute: `fleet.py` as the router (hostNetwork, physical IPs).
   Possible fix: Ray pods use hostNetwork, with `--node-ip-address` set to the physical IP; the administrator has to confirm whether hostNetwork may be used.
2. **Ray Serve LLM stream batching**: tokens are sent only once every 50 ms, adding up to 50 ms to TTFT (10% of the Strict threshold).
   Before measuring the SLO, set `LLMConfig(experimental_configs={"stream_batching_interval_ms": ...})` or the environment variable `RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS` (Ray 2.60 `llm_server.py` line 324).
3. **SLO thresholds**: HackMD says "the standard needs to be confirmed". The code computes both sets, so the measurements do not need to be redone.

## Next commands to run on the cluster (Ivan)

In the order of HackMD 12/06: 1.1 measure $C$ → 1.2 solve the LP → 1.3 basic experiments (4 GPU-count configurations × 5 loads) → stage 2.
All commands run from the repo root on the cluster host; run `scripts/check_no_cluster_info.sh` before committing results.

```bash
# 1.1: one vLLM pod per GPU type (same as smoke), load pod on the same node; the two GPU types can run at the same time. twin estimates about 43 measurements for the 5060 and about 39 for the 4090 (about 5.5 minutes each), about 4 hours.
TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
  CAPACITY_ARGS="--start 256=16,768=5.5,1536=2.2,3072=0.32" scripts/profile_incluster.sh
TARGET=vllm-smoke-4090 GPU=rtx4090 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
  CAPACITY_ARGS="--start 256=78,768=23,1536=11,3072=6.9" scripts/profile_incluster.sh

# 1.2: solve the LP from C, one plan for each of HackMD's 4 GPU-count configurations (4090 / 5060 = 1/12, 3/12, 3/6, 1/4)
C=results/profiling/<5060>/capacity.json,results/profiling/<4090>/capacity.json
for n in 12:1 12:3 6:3 4:1; do a=${n%:*}; b=${n#*:}
  python analysis/fleet_plan.py --capacity $C --slo strict --n rtx5060=$a,rtx4090=$b --out results/fleet/plan_strict_${a}x5060_${b}x4090.json
done

# 1.3 basic experiments (HackMD's 4 baselines; both LP groups sweep RR and Ray's built-in P2C and PrefixCacheAffinity within a GPU type)
#     run once per GPU-count configuration: 11 policies × 5 loads, about 3.5 minutes each, about 3.3 hours
#     for the other three configurations change PLAN (plan_strict_12x5060_1x4090, 6x5060_3x4090, 4x5060_1x4090) and the matching number of NODES_5060 / NODES_4090
PLAN=results/fleet/plan_strict_12x5060_3x4090.json LOADS=0.5,0.8,1,1.2,1.5 \
  POLICIES=rr,p2c,prefix,lp,lp_rr,lp_p2c,lp_prefix,lp_admit,lp_admit_rr,lp_admit_p2c,lp_admit_prefix \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
python analysis/fleet_report.py results/fleet/<run> --hackmd 0.5,0.05   # Strict; for Relaxed use --hackmd 1.5,0.1

# Stage 2 (HackMD has no experiment design; here components are added one at a time following 2.0 → 2.1/2.2/2.4 → 2.3, then each one is removed in turn)
#   a. single turn (Azure): 2.1, 2.2, 2.4
PLAN=results/fleet/plan_strict_12x5060_3x4090.json LOADS=0.5,0.8,1,1.2,1.5 \
  POLICIES=lp_p2c,hetero,hetero_nospill,hetero_nogate NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
#   b. multi-turn conversations (ShareGPT): 2.3 scenarios A and B. Re-solve the LP with λ_i following ShareGPT's length distribution; each run adds 60 seconds of warm-up, 7 policies × 5 loads take about 2.8 hours
python analysis/fleet_plan.py --capacity $C --slo strict --n rtx5060=12,rtx4090=3 \
  --sessions profiling/sharegpt_sessions.json --out results/fleet/plan_strict_sessions_12x5060_3x4090.json
PLAN=results/fleet/plan_strict_sessions_12x5060_3x4090.json SESSIONS=profiling/sharegpt_sessions.json THINK=5 \
  LOADS=0.5,0.8,1,1.2,1.5 POLICIES=p2c,prefix,lp_p2c,lp_prefix,hetero_noprefix,hetero_nosticky,hetero \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
```

`--start` is 0.7 × the Strict $C$ predicted by twin (v1) (`docs/twin.md` Section 5); a wrong guess only costs a few more grid points, and a guess that is too high is automatically filled in downward.
After measuring, compare with twin's predictions (T4, criterion in `docs/twin.md` Section 3): `results/twin/capacity.json`.
For the defaults of hetero's parameters (`HETERO_ARGS="--profile rtx5060=prefill:budget:α:kv,..."`) see `DEFAULT_PROFILE` in `profiling/fleet.py`;
the KV capacity is read at run time from each vLLM's `/metrics`, and the prefill speed can be replaced by the c=1 value measured in 1.1.
The predictions for 2.3 (fixed before measuring) are in `docs/research_log.md` 2026-12-10.

**Extra (not in HackMD)**: S3 of `docs/model.md` 10.3 (`lp` vs `weighted`, load 0.3 × 1.1^k, 3 seeds, about 5.2 hours per configuration),
only if everything above has been run and there is still time:
```bash
PLAN=results/fleet/plan_strict_12x5060_3x4090.json SEEDS=3 POLICIES=lp,weighted \
  LOADS=$(python3 -c 'print(",".join(f"{0.3*1.1**k:.3f}" for k in range(16)))') \
  NODES_5060=... NODES_4090=... LOADGEN_NODE=... scripts/fleet_compare.sh
```
(When weighted needs the ν speed ratios, add `--nu results/profiling/20261125t120618z-sweep-rtx4090/nu_merged_both_gpus.txt` to the `fleet_plan.py` of 1.2.)
