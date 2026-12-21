# HeteroServe — SLO-aware LLM serving on a heterogeneous GPU cluster

*English overview. The team works in Chinese; the detailed documents are `docs/model.md` (model and predictions),
`docs/router.md` (routing theory), `docs/status.md` (plan vs. progress) and `docs/research_log.md` (every experiment).*

## Problem

The Kubernetes cluster has **12 × RTX 5060 (8 GB) + 3 × RTX 4090 (24 GB)**. Ten 5060s were available for the fleet tests.
We served Qwen2.5-1.5B-Instruct with vLLM 0.29. The team aimed to maximize the request rate the cluster sustains while every
length bucket meets a latency SLO (p95 TTFT and p95 TPOT). Homogeneous load balancers — round-robin, and Ray Serve's
default power-of-two-choices — do not know which GPU is which or how long a request is.

## Architecture

See the [system diagrams](../README.md#architecture) for the measured LP + P2C path and the [Grafana guide](../monitoring/README.md) for replay and live telemetry. The diagram below focuses on the Stage 2 extension.

```
                 offline (stage 1)                                       online (stage 2)
 ┌──────────────────────────────┐   C[g][bucket]   ┌──────────────┐   x[g][bucket]   ┌────────────────────────────┐
 │ profiling/capacity.py        │ ───────────────▶ │ LP planner   │ ───────────────▶ │ serving/policy.py          │
 │ open-loop Poisson per bucket │                  │ (HiGHS)      │                  │ 1. pick GPU type (LP)      │
 │ search for max rate meeting  │                  │ - no-reject  │                  │ 2. 5060 stay vs migrate,   │
 │ p95 SLO + stable backlog     │                  │ - admission  │                  │    spill / KV backfill     │
 └──────────────────────────────┘                  └──────────────┘                  │ 3. prefix+token P2C in pool│
                                                                                      │ 4. token gate (/metrics)   │
                                                                                      └─────────┬──────────┬───────┘
                                                                     load generator as router   │          │ Ray Serve RequestRouter
                                                                     (profiling/fleet.py)       ▼          ▼ (serving/hetero_router.py)
                                                                                         vLLM replicas on 5060 / 4090
```

One policy implementation, two data planes: the load-generator router runs on the cluster today; the Ray Serve
`RequestRouter` adapter is tested end to end on a local Ray Serve cluster and waits for the cluster's cross-node
networking fix.

## Findings so far (real hardware unless marked)

| # | Finding | Evidence |
|---|---|---|
| 1 | Throughput ratio 4090 / 5060 is **3.4–4.1× and flat across prompt lengths** — a pre-registered prediction that the advantage grows with length failed. | `results/profiling/20261125t12*`, `docs/research_log.md` 2026-11-25 |
| 2 | Under a strict SLO (p95 TTFT ≤ 0.5 s, p95 TPOT ≤ 50 ms) on 2 × 5060 + 1 × 4090, length-aware LP routing sustained **30 req/s vs 18 for speed-weighted and P2C, 12 for round-robin**; under a relaxed SLO LP, speed-weighted and P2C tie at 36. Speed-weighted first failed on the **TTFT of 3072-token prompts** (p95 0.547 s), not on throughput or TPOT. The LP also kept each 5060 on a single class, so this run cannot separate "no long prompts on the slow GPU" from "no class mixing". *Post-hoc re-analysis, one run per point: a hypothesis. Tested since by S3 (finding 11).* | `results/fleet/20261203t063125z-fleet`, `analysis/fleet_report.py --hackmd 0.5,0.05` |
| 3 | Model for (2): if TTFT scaled by the unloaded latency $s$ depends only on utilization $\rho=\lambda/\nu$, the SLO capacity is $C=\nu\,h(D/s-1)$, so the SLO-capacity ratio is the throughput ratio times an amplification $A\ge1$ that grows as the slow GPU's $s$ approaches the deadline $D$ (bounded, ≈12 under M/D/1 for our 3.8× speed ratio). A 3072-token prompt takes 272 ms on a 5060, 54% of a 0.5 s budget; the model predicts the length-dependence of the ratio to be ≈4× under the strict SLO and ≈1.25× under the relaxed one. Predictions S1, S1b, S2, S3 are fixed before any capacity data; an independent audit corrected the first draft (utilization, limits, a false monotonicity conjecture) before data. | `docs/model.md` §10 |
| 4 | Ray Serve LLM adds up to **~50 ms to TTFT** by batching streamed tokens every 50 ms (TTFT lands on a 50 ms grid, E2E only +4 ms). Knob: `stream_batching_interval_ms` / `RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS`. | `results/profiling/20261125t1*-rayserve`, Ray 2.60 source |
| 5 | Two Ray Serve 2.60 custom-router pitfalls: the default request path never calls `RequestRouter.on_request_routed` (only with strict max-ongoing enabled), so token accounting must happen at choice time and be undone on retry; and returning `[]` from `choose_replicas` without `should_backoff` makes Ray retry in a loop that never yields the event loop, so completion callbacks never run and a waiting gate deadlocks (fixed with an event set on completion). | Ray 2.60 `router.py`, `request_router.py`; `serving/hetero_router.py`, `serving/test_hetero_router.py` |
| 6 | With several ingress routers, router-local token counters under-count by $(R-1)/R$. Merging replica snapshots with local deltas makes the per-replica estimate accurate (error std within 2% of the pre-registered formula) — but a token-budget gate is still unsafe: routers admit on the same snapshot (herding), 3× over budget and >1.2× budget 63% of the time at 80% load (R = 4). Sharding the budget is safe but waits 11× longer than an oracle; a safe multi-router gate needs coordination (a central capacity queue, which Ray ships as an experimental router). *Simulation that drives the real policy code.* | `analysis/multirouter_sim.py`, `docs/router.md` §11 |
| 7 | A **5-parameter step-level model of the vLLM V1 scheduler** (chunked prefill, KV blocks, preemption; approximately V1), calibrated only on single-GPU closed-loop sweeps. Each request's latency is exactly θ·ΔG (cumulative per-step features between two events), so for a frozen schedule the medians are linear in θ and NNLS solves them in 2–4 fixed-point iterations. The RTX 5060's fitted decode KV-read cost (49.7 ns/token) is close to the 64 ns implied by its 448 GB/s bandwidth; the 4090's is ~2× its bandwidth estimate. Held-out: on higher-concurrency sweeps it extrapolates TTFT far better than a saturation baseline (1.21× vs 2.60× median error; TPOT 1.15× vs 1.09×). Replaying the real 2 × 5060 + 1 × 4090 routing run request by request puts per-bucket p95 TTFT within 1.18× (median; 90th pct 1.39×). But the pre-registered pass/fail-level replay test is knife-edge: the first calibration passed it, the audit-corrected one fails it, and ±3% step time flips it — so the twin is not trusted within ~10% of an SLO threshold. An independent audit (9 findings) also caught a real bug in the cluster capacity search (the 12-run cap was shared across SLOs). An audit-motivated fix that replayed measured send times *failed* (open-loop replay of saturated closed-loop data is critically loaded, so the fixed-point iteration oscillates) and is reported as such. SLO capacities for both GPUs are published before the cluster measures them, with a pre-registered 0.7·ν baseline; the twin predicts that S1 fails its monotonicity clause because the 5060's short-prompt limit is TPOT, not TTFT. *Model predictions, labeled as such; the cluster test (T4) passed at its threshold, and S1 failed as predicted (finding 9).* | `analysis/twin.py`, `docs/twin.md`, `results/twin/` |
| 8 | **HAMi GPU slicing isolates memory only.** One 4090 split into 3 vGPUs of about a 5060's 8 GB: the slices hold **52% less KV cache** in total (each vLLM pays a fixed ~4.26 GiB; the pre-registered P5 formula missed by 10.05% against a 10% threshold). Loaded together, the 3 slices reach **0.78×** the whole card's throughput for decode-heavy requests (128 in / 1024 out) and **0.93×** for prefill-heavy ones (3072 / 64) — P6 passes. A fully loaded neighbour makes a slice's TPOT p50 **4.0× worse** (4.20 → 16.98 ms), and HAMi's compute cap (`gpucores=33`, confirmed applied in the pod as `CUDA_DEVICE_SM_LIMIT=33`) changes nothing: same idle latency, same 4.0× ratio, same throughput — P7 fails. CUDA graphs are not the cause: with `--enforce-eager` the cap still has almost no effect (pre-registered E1 fails); HAMi-core's utilization-feedback limiter is the remaining, untested suspect. *One GPU, one run per condition.* | `results/smoke/20261124T065931Z`, `results/profiling/20261214t*`, `docs/research_log.md` 2026-11-24 and 2026-12-14, `docs/status.md` (HAMi section) |
| 9 | **SLO capacity $C$ per GPU type and length bucket**, measured twice (15/16 cells identical). Under the strict SLO the 4090/5060 ratio is ≈4× for 256–1536-token prompts (3.6–4.1, lowest at 768) and **15.9× for 3072**; under the relaxed SLO 3.4–4.7×. So comparative advantage is not monotone in length (pre-registered S1 fails; S1b and S2 hold), and the optimal split is not a single length threshold. The 4090 hits a throughput cliff before either latency limit; 5060 short prompts fail on TPOT, long ones on TTFT. The twin's blind predictions were within 1.3× in 12/16 cells (T4 passes at its threshold). | `results/profiling/20261214t*-capacity-*`, `docs/research_log.md` 2026-12-14 / 12-15 |
| 10 | **Fleet comparison on 4 × 5060 + 1 × 4090, 6 × 5060 + 3 × 4090 and 10 × 5060 + 1 × 4090** (HackMD 1.3; 10/1 in place of 12/1): with one seed the LP split with load-aware choice inside a GPU type met the strict SLO up to its planned capacity on 4/1 and 6/3 (42.2 and 95.2 req/s), about twice the best class-unaware router. **With 3 seeds on a 0.05 grid the advantage over the best class-unaware router (Ray's prefix-affinity router) is 1.50× on 4/1 (37.96 vs 25.31 req/s), 2.00× on 6/3 (95.22 vs 47.61) and 1.19× on 10/1 (68.48 vs 57.67)**; on 10/1 the single 4090 serves the longest prompts at its capacity and is what fails first. P2C's pass at low load depends on the arrival sequence. Random choice inside a type is the weak point (33.7). Above capacity nothing meets the SLO; admission control keeps 27–34 SLO-meeting req/s at 1.2× versus 10–17 without. The stage-2 router adds nothing over the LP split on single-turn load; its gate (queueing at the router) lowers the SLO-meeting rate in overload. With 3 seeds near capacity, spill and the gate cannot be told apart from the LP split, and no policy meets the SLO at exactly the planned capacity on every arrival sequence (one seed tips all four into a growing backlog), so single-seed passes at 1.0× are not robust. On multi-turn ShareGPT (4/1 and 6/3), the router-side prefix LRU raises vLLM's cache hit rate at every load (P23-3); the router almost always migrates a conversation to the 4090 (P23-1 fails on both), and staying helps once the single 4090 of 4/1 queues (P23-2 holds with 3 seeds; it failed by a hair with one). | `results/fleet/20261214t*` … `20261220t*`, `docs/research_log.md` 2026-12-14 … 12-20 |
| 11 | **S3 on 4/1, 6/3 and 10/1**: with 3 seeds, LP goodput under the strict SLO is **1.95×** speed-weighted routing on 4/1 (36.1 vs 18.5 req/s), **1.21×** on 6/3 (81.5 vs 67.3, the smallest gap the ≥ 1.2 criterion accepts) and **1.95×** on 10/1 (61.7 vs 31.7); under the relaxed SLO equal on 4/1 and 6/3 and 1.10× on 10/1. weighted fails on the longest prompts it leaves on the 5060s. 10/1 replaced 12/1 (only 10 5060s exist; pre-registered, same plan structure) and 12/3 equals 4/1 at three times the size, so S3 **passes with that deviation** and stays undecided as registered. | `results/fleet/20261215t012728z-fleet`, `20261216t072653z-fleet`, `20261216t232316z-fleet` |

## Systems problems found and fixed on the cluster

- **WireGuard star topology through a cloud hub**: node addresses route every node-to-node packet through AWS
  (135 ms RTT even between two GPUs in the same room); the physical network is 0.2 ms. Experiments use host networking on
  physical IPs. Also the likely cause of broken cross-node pod networking.
- **Load generator artifacts**: 10 s stalls = two 5 s DNS resolver timeouts behind aiohttp's 10 s DNS cache; connection
  resets = reusing a keep-alive connection the server (uvicorn, 5 s idle) was closing (reproduced locally at 10× time
  compression: 41 failures in 6,476 requests before the fix, 0 after). After both fixes, 86,016 cluster requests had
  zero failures.
- **Config that silently did not apply**: `RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S` in a deployment's `runtime_env` does not
  reach the router; found because a pre-registered simulator-vs-Ray check failed, verified with `gc` inside the replica.

## Method

- Pre-registration: estimators and pass/fail rules are fixed before data (`analysis/estimate.py` D1–D20,
  `docs/model.md` §6 and §10.3); failed predictions are reported, not rewritten.
- Statistics: p95 with bootstrap CIs; a load level only "passes" if the backlog is not growing (slope significance with
  an AR(1)-corrected standard error), because short windows overstate capacity near saturation.
- Testing without GPUs: `serving/fake_vllm.py` is an OpenAI-compatible vLLM emulator (continuous batching, chunked
  prefill, KV blocks, recompute preemption) used to validate the measurement and routing tools before cluster time.
  Its results are never reported as data.
- Calibrated twin: the same emulator engine runs in virtual time with parameters fitted to real sweeps; its predictions
  are pre-registered against held-out real data (`docs/twin.md`: T2 passed, T3 knife-edge — passed then failed after the audit fix; T4 passed at its threshold on the cluster, finding 9).
- Independent adversarial audits of derivations and code before data (the 12/07 audit found 9 errors, all fixed, with regression tests).
- Every number in the docs comes from a committed result file and a script.

## Status and next steps

See `docs/status.md`. Done: throughput ν, SLO capacity $C$, LP plans, the fleet comparison on 4/1, 6/3 and 10/1 (with the class-unaware baselines repeated with 3 seeds), stage 2 on 4/1 and 6/3 (2a with 3 seeds on both, 2b on both), S3 on 4/1, 6/3 and 10/1, HAMi P5–P7.
2a was repeated with 3 seeds near capacity: spill and gate cannot be told apart, and a pass at exactly the planned capacity depends on the arrival sequence. 1.3 on 6/3 is measured (third attempt; the first two were stopped by a node that could not start pods and by a node's unattended-upgrade crashing a running vLLM), and S3 on 6/3 passes with no margin (1.21). With only 10 5060s, S3 ran on 10/1 in place of 12/1 (pre-registered, same plan structure) and passes (1.95), so S3 passes with that deviation. 12/1 as registered and HAMi P8 wait for the two powered-off 5060s;
Ray Serve as the data plane waits for cross-node networking; a multi-router cluster run needs new code.
