# Deepening the project: the distributed systems angle (survey of 2026-11-24)

> **HackMD is authoritative**: the project's problem and goals are correctly defined by [vincentCH's HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe) (mirrored in the repo as `research/survey_vincentCH.md`). This document moves the focus to distributed systems, which departs from the HackMD's core problem; it is only a side topic (2026-11-25, see `research/notes_1124_response.md`).
>
> **Outcome (2026-12-16)**: directions 1 and 2 became the stage-2 router (`serving/policy.py`) and the multi-router analysis (`docs/router.md` 11); direction 5 (energy) was measured on 2026-11-25 (`analysis/gpu_power.py`); directions 3, 4 and 6 were not pursued.

This follows Phase 0 of the research process: "list alternative directions and compare them with the closest prior work". The three surveys (SLO, ecosystem, academic prior work) were done by different agents; key claims were spot-checked against the source code or arXiv (marked ✔). **There is no measurement data yet.**

## 1. Conclusions

- **The current contribution statement needs to change**.
  - Point 2 (the threshold theorem for two GPU types) is high-risk as a novelty claim: fractional knapsack is textbook material, and the fractional allocation in Demystifying (arXiv 2502.00722) already covers it.
  - The router hierarchy in point 3 must include **weighted round-robin** (allocation in proportion to capacity, ignoring class), which statically achieves $\Lambda_{\text{pool}}$.
  - To the claim that "slicing helps even allocation", a reviewer can answer "then just use weighted round-robin"; we must compare against it.
- **Name collision**: the system in arXiv 2603.12707 (2026-03) is also called HeteroServe (multimodal, 4090 + A100) ✔. We suggest the team rename the project.
- **The real gap is in the distributed part**:
  - Ray Serve cannot route requests across GPU types by request class;
  - each router (in Ray Serve LLM the default is one per ingress replica) routes on its own stale queue information, seeing only the value from the last time it sent a request (details in `docs/router.md` Section 1);
  - in-flight streaming requests have no recovery mechanism when a replica dies.

  All three can be built on existing theory, and most of the development for routing and fault tolerance does not need the cluster.
- **Recommendation**: make the main line a "heterogeneity-aware distributed router" (directions 1 + 2), plus "fault tolerance for in-flight requests" (direction 3); do the energy measurement (direction 5) along the way.

## 2. Verified ecosystem facts

| Fact | Implication | Source |
|---|---|---|
| Ray Serve 2.60 has a custom router API: `RequestRouter.choose_replicas()` (alpha, since 2.47), which can read a replica's `node_id`, `replica_metadata` (reported once when the replica starts), and `routing_stats` (pulled by the controller every 10 seconds) ✔ | The router can know which GPU type each replica is on and how much KV capacity it has | `ray-2.60.0` `python/ray/serve/_private/request_router/` |
| Each proxy / handle has its own router; the queue length is **a number of requests** (not tokens). The cache is updated to the true value on send, decremented by one with its timestamp refreshed when one of the router's own requests completes, and only expires after 10 seconds without an update (`RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S = 10.0` ✔; corrected after the 2026-11-24 review) | Multiple routers each decide on stale information → they may all pile onto the same replica (herding) | `constants.py:552` |
| Ray Serve LLM's `accelerator_type` only accepts a built-in list, validation logic ✔; the list contains no GeForce (survey finding, I did not check each entry) | We cannot use `accelerator_type` to specify 5060 / 4090 | `llm_config.py:402-410` |
| `build_openai_app` does not allow two configs to use the same model ID | For the same model, either one deployment spans multiple GPU types, or we write our own ingress to split traffic between two deployments | `builder.py` L206 (survey finding) |
| Ray Serve only retries **at assignment time** (`ActorUnavailableError`); requests that have already started streaming are not resent. vLLM 0.29 has no request or KV migration; Llumnix only supports vLLM 0.18 | In-flight requests simply fail when their replica dies | `router.py` ~L1096 (survey finding) |
| Serve's autoscaler decides by "number of in-flight requests", separately for each deployment; the KubeRay autoscaler v2 only looks at pending resources and the static `priority` of worker groups | There is no SLO signal between the two control loops, and neither knows which GPU type is more cost-effective | Ray 2.60 docs, KubeRay v1.7.3 types |
| KV of Qwen2.5-1.5B: 2 × 28 layers × 2 KV heads × 128 × 2 bytes = 28 KiB/token ✔ (`kv_capacity.py`) | A 2k-token context ≈ 56 MiB; about 0.5 seconds over 1 GbE, about 0.05 seconds over 10 GbE | — |

## 3. Prior work and the remaining space

| Prior work | What it did | What it did not do (relative to us) |
|---|---|---|
| Demystifying (2502.00722) ✔ | MILP for heterogeneous GPUs (including the 4090): which GPUs to buy and how to allocate workload types | Fixed hardware, online router, KV saturation on 8 GB GPUs, slicing |
| Mélange (2404.14527), AIBrix GPU optimizer | Decide how many GPUs of each type to rent based on throughput per length range | Fixed hardware; AIBrix's router ignores class |
| llm-d `context-length-aware` / `accelerator-capability-aware` ✔ | Routes requests to different pods / accelerators by token-count range; **the ranges are set manually by the administrator as labels** (#1868, opened 2026-07, PR #1873 merged 2026-10) | How to choose the ranges, whether the ranges are optimal, how far it is from the upper bound |
| Dynamo GlobalRouter | Selects a pool by looking up a hand-written table keyed on (prompt length, TTFT target) | Same as above |
| Hurtado-Lange & Maguluri (2004.00538) ✔ | On heterogeneous servers, power-of-d is in general **not** throughput optimal; gives necessary and sufficient conditions | LLM, KV constraints |
| Mitzenmacher (TPDS 2000), Join-Idle-Queue, LED (2002.08908) | Under stale information, sending to the server that "looks the least busy" causes herding; picking the better of two random choices is more stable | LLM, KV constraints, Ray Serve's actual caching mechanism |
| DLB (Google, 2609.21079) ✔ | Distributed load balancing for generative AI, peer probing, heterogeneous hardware, 22 months in production | We first need to read its theory part to confirm how much it overlaps |
| Llumnix, SpotServe, KevlarFlow, DéjàVu | Request / KV migration, failure recovery | Ordinary Ethernet, small models (recomputation is cheap), Ray Serve |
| Cake, CacheGen, LMCache | Decide whether to transfer KV or recompute based on bandwidth | The break-even point for a 1.5B model over 1–10 GbE |
| Knoop & Holtmann (2601.09527) | Per-token cost and energy for single GPUs such as the 5060 Ti | Joules/token of the 5060 8 GB vs the 4090 under serving load and KV saturation |

## 4. Candidate directions

| # | Direction | Distributed-systems focus | Novelty risk | Needs the cluster | Effort |
|---|---|---|---|---|---|
| 1 | **Heterogeneity-aware router**: a custom Ray Serve `RequestRouter`, with the replicas of one deployment spread across 5060 / 4090 / slices; replicas report their GPU type and `num_gpu_blocks`; the router classifies requests by input length against thresholds computed by the LP, then looks at load within a class; the thresholds are updated online from the measured ν̂ | Request routing, load balancing, using the theoretical upper bound (Λ_thr) as the yardstick | Medium (llm-d has the mechanism but its thresholds are manual; our difference is where the thresholds come from, KV constraints, and how far from the upper bound) | Not for development (fake replicas), yes for evaluation | 3–4 weeks |
| 2 | **Multiple routers under stale state**: measure herding and tail latency with 1 / 2 / 4 / 8 routers (ingress replicas) and different cache times; switch to token-based load, and push-based or lease-based state | Distributed state, consistency and freshness, the classic herding problem | Low–medium (the theory is mature; DLB must be read) | Development and most experiments can use fake replicas | 2–3 weeks (shares code with 1) |
| 3 | **Fault tolerance for in-flight requests**: when a replica dies, resend "prompt + tokens generated so far" to another replica at the routing layer so that the client's stream continues; fault injection (deleting pods, shutting down nodes) to measure recovery time and SLO loss; use the 28 KiB/token model to estimate "move the KV or recompute" | Failure domains, retry semantics (no duplicated output tokens), recovery time | Low–medium (Dynamo resends; we do it on Ray Serve and quantify recomputation vs transfer) | Not for development; yes for fault experiments (touching only our own pods) | 2–3 weeks |
| 4 | **SLO autoscaling on fixed hardware**: Ray's application-level autoscaling policy (2.60 beta) + KubeRay group priority, deciding which GPU type to turn on from the LP's marginal value | Two-layer control loops, stability, reaction latency | Medium (AIBrix / Mélange are in the GPU-rental setting) | Yes | 3 weeks |
| 5 | **Energy**: record power during the sweep, and compute joules/token for each GPU type | Not distributed | Low (descriptive) | Yes (runs together with the sweep) | 2–3 days |
| 6 | Prefill / decode disaggregation across GPU types (4090 prefill, 5060 decode, KV over TCP) | Network transfer | Low, but very likely a negative result | Yes | 4 weeks or more; high configuration risk for NIXL / Mooncake over TCP |

## 5. Recommended combination and order

1. **Now (no cluster needed)**:
   - use the fake vLLM server in `profiling/test_sweep.py` to simulate "GPUs" of two speeds, and develop direction 1's router and direction 3's resending on a local Ray;
   - most of direction 2's herding experiments can also be done locally.
2. **After the smoke test and the sweep**: compute the thresholds from the measured ν̂, and compare routers on the cluster: P2C (default), round-robin, **weighted round-robin**, llm-d-style fixed ranges, PrefixCacheAffinity, and our router. The goal is to see where each router falls among Λ_RR, Λ_pool, and Λ_thr.
3. **Fault experiments** (direction 3): delete only our own pods, and agree on a time slot with the administrator in advance.
4. Add direction 5 to the sweep; do direction 4 if there is time; do not do direction 6.

## 6. Impact on Phase 0 (needs team agreement)

- **Change the contribution statement to**:
  - **New method**: a router that derives traffic-split thresholds from measured capacity and an LP, plus a load signal that tolerates stale state;
  - **New understanding**: how much multiple routers with stale information cost on KV-constrained heterogeneous replicas, and the break-even point between recomputation and moving KV for fault tolerance;
  - **Characterization**: P1, P2, P5–P7 unchanged.
- Theorem 1 is demoted to a tool (computing thresholds for the router), not the main novelty.
- Add weighted round-robin to the router hierarchy; the slicing conclusion in Section 7 must be compared against it.
- For the new parts, follow the process: first write the theory and predictions (Phase 1), then implement.
- Rename the project.

## Sources

- Ray 2.60.0 source code (`ray-2.60.0` tag): `python/ray/serve/_private/request_router/`, `python/ray/serve/_private/constants.py`, `python/ray/llm/_internal/serve/core/configs/llm_config.py`.
- Release-tag source code and docs of KubeRay v1.7.3, vLLM v0.29.0, AIBrix v0.8.0, llm-d v1.0.0, Dynamo v1.6.2, HAMi v2.9.0 (ecosystem survey).
- llm-d-inference-scheduler issue #1868, PR #1873 ✔.
- arXiv: 2502.00722 ✔, 2404.14527, 2603.12707 ✔, 2004.00538 ✔, 2002.08908, 2609.21079 ✔, 2511.00807 ✔, 2406.03243 (Llumnix), 2311.15566 (SpotServe), 2601.22438 (KevlarFlow), 2403.01876 (DéjàVu), 2410.03065 (Cake), 2310.07240 (CacheGen), 2601.09527.
- M. Mitzenmacher, "How useful is old information?", IEEE TPDS 11(1), 2000.
