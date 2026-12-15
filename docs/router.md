# Heterogeneity-aware router and stale state (Phase 1: model, derivations, predictions)

> **HackMD is authoritative**: the project's problem and goals are correctly defined by [vincentCH's HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe) (mirrored in the repo at `research/survey_vincentCH.md`). This document computes the routing fractions with ν, which does not match HackMD; until it switches to the capacity μ under the SLO, the predictions in Section 5 are not executed (2026-11-25, see `research/notes_1124_response.md`).

Drafted 2026-11-24, revised the same day after an independent review (see `docs/research_log.md`). For the directions see directions 1 and 2 in `research/directions.md`. Notation follows `docs/model_v2_nu.md`.

> **Status (2026-12-16)**: live parts are Section 1 (Ray Serve 2.60 routing internals), Section 9 (simulator vs real Ray Serve) and Section 11 (multiple routers; used by `serving/policy.py`). Sections 2–8 and 10 are the ν-based model of 11-24/25, kept for the record: R-P1 to R-P4 were never run on the cluster.
> The follow-up sweep in Section 10 was done on 2026-11-25: all 15 classes saturated, ratio 3.37–4.10, so the Lemma R5 bound is 4.10 / 3.37 = 1.22 < 1.235 and R-P1 is indistinguishable from WRR by the rule below; P2 failed. Router comparisons under the SLO were run instead as HackMD 1.3 and stage 2 (`docs/status.md`).

## 1. How Ray Serve 2.60 actually routes (from reading the source, `ray-2.60.0`)

- The **default router** is power-of-two-choices (`request_router/pow_2_router.py`): it picks two replicas at random and chooses the one with the shorter "queue length" that is willing to accept. Queue length = the number of in-progress **requests** on the replica; tokens are not considered.
- **Who routes**: every proxy and every DeploymentHandle has its own router.
  - Ray Serve LLM's default app (`build_openai_app`): the proxy first hands the request to an OpenAiIngress replica, and the handle inside the ingress replica then routes it to an LLMServer. Direct streaming is off by default (`RAY_SERVE_LLM_ENABLE_DIRECT_STREAMING`, `ray/llm/_internal/serve/constants.py`).
  - So **the number of routers in front of LLMServer = the number of ingress replicas**, not the number of proxies.
- **Queue-length cache**: enabled by default outside Ray Client (`default_impl.py:214`, `enable_strict_max_ongoing_requests`). Router $r$ keeps a value and a timestamp for replica $i$ (`ReplicaQueueLengthCache` in `request_router/common.py`):
  - **On send**: first increments the value by +1 (`on_send_request`, `router.py:1055`). The replica then returns its current true number of in-progress requests (including this one), and $r$ overwrites the value with it (`on_new_queue_len_info`, `router.py:1068`).
  - **When its own request completes**: decrements by one only if the value is valid, and `update()` **also refreshes the timestamp** (`decrement_queue_len_cache`).
  - A value that has not been updated for more than 10 seconds becomes invalid (`RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S = 10.0`, `constants.py:552`).
  - **How P2C uses the cache** (`_select_from_candidate_replicas` in `request_router.py`):
    - if at least one of the two candidates has a valid value (and is not full), it chooses only among the valid candidates;
    - the invalid one is probed in the background, and the result is only written into the cache and does not take part in this decision;
    - only when both are invalid does it probe on the spot.
    - A full replica (value ≥ `max_ongoing_requests`) is also probed, but this never happens with the LLM default of $10^9$.
  - So $r$'s view of $i$ is frozen at "the moment $r$ last sent a request to $i$". Requests sent or completed by **other routers** after that are all invisible; while $r$'s own requests keep completing on $i$, the old value keeps being refreshed and never expires. This is the model in Section 4.
- **Locality-aware routing**:
  - The proxy's router by default first tries replicas on the same node, and only tries once (`RAY_SERVE_PROXY_PREFER_LOCAL_NODE_ROUTING` defaults to 1, `constants.py:463`).
  - DeploymentHandle does not do this by default (`_prefer_local_routing = False`, `_private/handle_options.py:21`).
  - So Ray Serve LLM's default app has **no locality-aware routing** on the ingress → LLMServer hop.
  - Only when direct streaming is enabled, or the LLM deployment is itself the ingress, does the proxy's locality-aware routing act on the LLM replicas. In that case, since `max_ongoing_requests` = $10^9$ never rejects, a request entering on a node that has a replica is always handed to the local replica. This is only an inference from reading the code, **not tested**.
  - Same-AZ preference (default 1) exists in every router, but has no effect when the nodes have no AZ label.
- **Custom router**: `RequestRouter.choose_replicas(candidate_replicas, pending_request)` returns tiered candidate replicas (alpha API).
  - `RunningReplica.replica_metadata` is a dict the replica reports once at startup with `record_replica_metadata()`; it can hold the GPU type and `num_gpu_blocks`.
  - The request parameters are in `pending_request.args` / `kwargs`.
  - **Do not add `FIFOMixin`**: it hands the replica chosen for request X to the earliest waiting request (hit during implementation, see `serving/hetero_router.py`).

## 2. Model

- GPU type $g$ has $N_g$ replicas (in total $N=\sum_gN_g$); class $c$ makes up a fraction $p_c$ of arrivals; Poisson arrival rate $\lambda$; saturated throughput $\nu_{g,c}$.
- **Classes**: the router sees only the input length and does not know the output length, so class = input-length grid point, and the outputs within the same grid point are merged per Corollary 1 (`merge_classes`). $\nu$ and $\Lambda$ below are all merged values.
- **Work**: the work of a class-$c$ request on GPU type $g$ is $w_{g,c}=1/\nu_{g,c}$ (replica·seconds). A1a, A1b, A5 follow `docs/model_v2_nu.md`.
- **A6 (full speed under backlog)**: when a replica has enough requests, it processes 1 unit of work per second; with few requests it may be slower, because the batch is not full.
  - The simulator represents this as "per-request rate = min(1/n, $\kappa_g$)": $\kappa_g$ is how fast a single request can run, and $\kappa_g=1$ means full speed even with only one request.

**Routers**

| Name | Rule | Uses class? | Stability threshold |
|---|---|---|---|
| RR | Round-robin over all replicas | No | $\Lambda_{\text{RR}}$ (Lemma 3) |
| WRR | Each replica of type $g$ gets a fraction $\propto 1/L_g$ | No | $\Lambda_{\text{pool}}$ (Lemma R0) |
| P2C | Ray default: two at random, pick the one with fewer requests | No | $\le\Lambda_{\text{P2C}}\le\Lambda_{\text{pool}}$ (Lemma R4) |
| **SB** (ours) | Class $c$ picks GPU type $g$ with probability $x_{g,c}$ ($x$ is the LP solution), then chooses among the replicas of that type | Yes | $\Lambda_{\text{thr}}$ (Theorem R1: JSW within a type; Conjecture R1': P2C within a type) |

SB has two options for the within-type choice:
- **JSW**: least remaining work. It needs the exact remaining work, which the router cannot actually see (output length unknown, requests partially completed), so it is only a **theoretical baseline** (oracle).
- **P2C**: the one with fewer requests among two random replicas of the same type. This is the implemented version (`serving/hetero_router.py`).

## 3. Results

**Lemma R0 (weighted round-robin achieves Λ_pool)**

- A static class-oblivious split in which each replica of type $g$ gets a fraction $y_g$, $\sum_gN_gy_g=1$. The stability condition is, for every $g$ with $y_g>0$: $\lambda y_gL_g<1$.
- Taking $y_g\propto1/L_g$ ($y_g=0$ for types with $L_g=\infty$), the stability threshold is exactly $\sum_gN_g/L_g=\Lambda_{\text{pool}}$. When all types have $L_g=\infty$, $\Lambda_{\text{pool}}=0$.
- This is the "achievable" half of Lemma 1b in `docs/model_v2_nu.md`, written here as a concrete router.

*Proof*: maximizing $\min_g1/(y_gL_g)$ subject to $\sum_gN_gy_g=1$ requires all $y_gL_g$ to be equal. ∎

*Implication*: WRR reaches the upper bound of any class-oblivious router without slicing, so "slicing helps RR" (Lemma 5) should in practice be compared against WRR.

**Lemma R4 (upper bound for power-of-d)**

For a router that, for each request, picks $d$ distinct replicas at random and chooses only among these $d$ (class-oblivious), the stability threshold satisfies:

$$\Lambda_{\text{P}d}\le\min_{B}\frac{\text{pool}(B)}{q_B},\qquad q_B=\binom{|B|}{d}\Big/\binom{N}{d}$$

$B$ is the union of the replicas of any set of GPU types, $\text{pool}(B)=\sum_{g\in B}N_g/L_g$.

*Proof*:
1. Requests whose $d$ candidates are all in $B$ can only be sent into $B$. Drawing the candidates is independent of the class, so these requests are an independent Poisson split with rate $\lambda q_B$, and their class proportions are still $p$.
2. Other requests may also enter $B$, which only adds more. The router is class-oblivious, so the class proportions of all requests entering $B$ are $p$.
3. Applying Lemma 1b to $B$: the rate into $B$ must be $\le\text{pool}(B)$, so $\lambda q_B\le\text{pool}(B)$.
4. When $B$ = everything, $q_B=1$, which gives $\Lambda_{\text{pool}}$. ∎

*On our cluster* ($d=2$, $B$ = the 12 5060 GPUs, $q_B=132/210$):

$$\Lambda_{\text{P2C}}/\Lambda_{\text{pool}}\le\frac{1.591}{1+0.25\,L_{5060}/L_{4090}}$$

When the 4090 is more than 3.49x faster than the 5060 ($L_{5060}/L_{4090}>3.49$), this ratio is $<0.85$, and the original interval $[0.85,1.05]\times\Lambda_{\text{pool}}$ of P4b in `docs/model_v2_nu.md` cannot possibly pass. P4b has been changed to use $\Lambda_{\text{P2C}}$ as the reference (see the correction in that section).

**Theorem R1 (stability threshold of SB + JSW)**

Under A1a, A1b, A5, A6, let $x$ be the optimal solution of the LP on $\nu$, and let the work of every class on every GPU type be bounded by $w_{\max}$. When SB uses JSW (exact remaining work) within a type, it is stable for all $\lambda<\Lambda_{\text{thr}}$.

*Proof*:
1. Splitting Poisson arrivals by independent probabilities, what GPU type $g$ receives is still Poisson, and its work arrival rate is $\lambda\sum_cp_cx_{g,c}/\nu_{g,c}$. The LP constraints give $\Lambda_{\text{thr}}\sum_cp_cx_{g,c}/\nu_{g,c}\le N_g$, so this rate is $\le(\lambda/\Lambda_{\text{thr}})N_g<N_g$.
2. When **a replica runs at full speed as long as it has any request** ($\kappa_g=1$, the simulator default): each replica's remaining work evolves exactly like that of an FCFS server. JSW is then a central-queue M/G/$N_g$ FCFS, which is stable when the work arrival rate is $<N_g$.
3. **General A6** (slower with few requests): JSW keeps the remaining work of the replicas within $w_{\max}$ of each other. So when the total work is large, every replica has a lot of work and many requests, and therefore runs at full speed; the argument of point 2 still holds. ∎

**Conjecture R1' (SB + within-type P2C)**: when P2C (by request count) is used within a type instead, the stability threshold is still $\Lambda_{\text{thr}}$.
- Reason: replicas of the same type are identical, and power-of-d is throughput optimal for identical servers (Hurtado-Lange & Maguluri 2020, arXiv 2004.00538).
- But that result's model (discrete time, single class) differs from ours, so it is listed as a conjecture. It holds in simulation (Section 6).

**Lemma R2 (capacity estimation error)**

If $(1-\varepsilon)\nu_{g,c}\le\hat\nu_{g,c}\le(1+\varepsilon)\nu_{g,c}$ for all $g,c$ ($\varepsilon<1$), and solving the LP with $\hat\nu$ gives $\hat x$, then SB + JSW (with the true remaining work) is stable for all $\lambda<\Lambda_{\text{thr}}(\nu)\,(1-\varepsilon)/(1+\varepsilon)$.

*Proof*:
1. The LP value is monotone and homogeneous of degree one in the capacities, and $\hat\nu\ge(1-\varepsilon)\nu$, so $\Lambda(\hat\nu)\ge(1-\varepsilon)\Lambda(\nu)$.
2. The actual work arrival rate is $\lambda\sum_cp_c\hat x_{g,c}/\nu_{g,c}\le(1+\varepsilon)\lambda N_g/\Lambda(\hat\nu)$.
3. When $(1+\varepsilon)\lambda<\Lambda(\hat\nu)$ it is $<N_g$; then apply points 2 and 3 of R1. ∎

(The review checked this with 3000 random LP instances: no violations, and the lower bound is tight.)

**Exact value**: given $\hat x$ and the true $\nu$, the threshold of SB + JSW is

$$\lambda_{\max}(\hat x)=\min_g\frac{N_g}{\sum_cp_c\hat x_{g,c}/\nu_{g,c}}$$

R-P2 uses this value, not the lower bound of R2.

**Proposition R3 (value of knowing the output length)**

- When only the input length is seen, SB's threshold is the $\Lambda_{\text{thr}}$ of the merged problem; when the output length is known, it is the $\Lambda_{\text{thr}}$ of the original problem.
- By Corollary 1, the merged allocation is a feasible solution of the original problem, so the former $\le$ the latter.
- The difference between the two is the maximum capacity gain that "predicting the output length" can bring, and it can be computed from $\hat\nu$ before running experiments (a descriptive result).

## 4. Multiple routers under stale state

**Model**:
- $R$ routers (in Ray Serve LLM's default app = the number of ingress replicas), each receiving Poisson arrivals at rate $\lambda/R$.
- The load router $r$ sees for replica $i$ is $v_{r,i}=q_i(\tau_{r,i})-d_{r,i}$:
  - $\tau_{r,i}$ is the time $r$ last sent a request to $i$ (or probed $i$), and $q_i(\tau_{r,i})$ is the true number of requests at that time;
  - $d_{r,i}$ is the number of $r$'s own requests completed on $i$ since then (lower bound 0).
- The value becomes invalid $T$ seconds after its last update (send, probe, completion of an own request). Ray has $T=10$ seconds; $T=0$ means re-probing every time.
- P2C uses the cache according to the rules in Section 1: candidates with a valid value take priority, and invalid ones are probed in the background.
- The staleness is roughly "how often $r$ sends a request to $i$", about $RN/\lambda$ seconds, so the larger $R$, the staler. With only one router, all traffic is its own, so a valid value is always exact (checked by `test_routesim.py`).

**Mechanism**:
- $r$ cannot see anything other routers sent after $r$ last sent to $i$, so a replica that was just filled up by others still looks idle to $r$.
- The classic analysis (Mitzenmacher, TPDS 2000, by analysis and simulation) shows: with stale information, sending to the "least loaded-looking" one causes herding, whereas comparing only two random ones is much more robust. But its model is a periodically updated bulletin board, which differs from Ray's per-router caches.

**Questions to answer**:
1. For $R\in\{1,2,4,8\}$ and $T\in\{0,10\}$ seconds, how severe are P2C's tail latency and load imbalance?
2. Do heterogeneous GPUs make it worse?
3. How much can push-based updates (each replica pushes its load to all routers every $\Delta$ seconds) remove?
   - Work-based P2C is compared only at $T=0$ or with push: the simulator's cached values do not decrease as service progresses, which would be unfair to it.

## 5. Predictions (values are filled in after the simulator computes them from the measured ν̂ and κ and they are committed, before any routing experiment, and are not changed afterwards)

**Prerequisites**:
- Calibrate $\kappa_g$ with the sweep's latency at c=1: $\kappa_g$ = median$_c$ [ $(1/\hat\nu_{g,c})$ / single-request latency ].
- The review found that the R-P3 effect is very sensitive to $\kappa$: in the toy example, the P99 ratio of $T=10$ to $T=0$ is about 2.1 at $\kappa=1$ and about 1.3 at $\kappa=1/8$ (descriptive output of `test_routesim.py`).

**Predictions**:
- **R-P1 (R1')**: on the cluster, the maximum stable arrival rate (as defined in `docs/model_v2_nu.md` Section 4) of SB (P2C within a type) falls in $[0.85,1.05]\times\Lambda_{\text{thr}}(\hat\nu)$.
  - **Baselines**: Ray's default P2C, with upper bound $\Lambda_{\text{P2C}}(\hat\nu)$ (Lemma R4); and WRR, $\Lambda_{\text{pool}}(\hat\nu)$.
  - **Non-triviality**: it can be distinguished from WRR only if $\Lambda_{\text{thr}}/\Lambda_{\text{pool}}\ge1.05/0.85=1.235$; against P2C it requires $\Lambda_{\text{thr}}/\Lambda_{\text{P2C}}\ge1.235$. Compute these before running; if not met, declare it indistinguishable.
- **R-P2 (estimation error)**:
  - Deliberately multiply $\hat\nu$ by $(1\pm0.2)$ (with the sign drawn independently for each (GPU type, class), using a draw fixed in advance) and then compute $\hat x$.
  - Prediction: the maximum stable arrival rate falls in $[0.85,1.05]\times\lambda_{\max}(\hat x)$, where $\lambda_{\max}$ is computed with $\hat\nu$ as the true capacity (the exact value in Section 3).
  - This also depends on R1'.
- **R-P3 (herding)**:
  - Conditions: $R=8$, load = 0.8 × the maximum stable arrival rate of P2C at $T=0$ as computed by the simulator. Before measuring, confirm on the cluster that both $T=0$ and $T=10$ are stable at this load.
  - Prediction: the P99 latency ratio of $T=10$ to $T=0$ falls in the interval given by the simulator (the range over at least 5 seeds, widened by ±15%).
  - **Baseline**: "stale information has no effect", ratio ≈ 1. If the simulator's interval contains 1, R-P3 is declared indistinguishable.
- **R-P4 (push-based updates)**: under the same conditions, the increase (relative to $T=0$) with push ($\Delta=0.5$ seconds) falls in the interval given by the simulator. Tested only if R-P3 is distinguishable.

## 6. Phase 2: simulator checks and review (2026-11-24)

`analysis/test_routesim.py` (about 10 seconds):
- processor sharing: the mean latency of a single replica matches M/D/1-PS's $w/(1-\rho)$ (error < 8%).
- The four thresholds of the toy example (5060-type ν = (4, 1), 4090-type ν = (8, 6), 12 + 3 replicas, the two classes half each) are, in order: $\Lambda_{\text{RR}}=24$, $\Lambda_{\text{P2C}}\approx30.5$, $\Lambda_{\text{pool}}\approx39.8$, $\Lambda_{\text{thr}}=48$.
  - RR, WRR, SB+JSW, SB+P2C, P2C are all stable at 0.9x and unstable at 1.1x their respective thresholds, corresponding to Lemma 3, R0, Theorem R1, Conjecture R1', Lemma R4 respectively.
  - The upper bound of Lemma R4 is tight in this example.
- With one router, a valid value in the cache always equals the true number of requests.
- In 200 random instances, the $\Lambda_{\text{P2C}}$ upper bound is always $\le\Lambda_{\text{pool}}$.

The independent review (another agent) found 4 WRONGs, all fixed; details are in the research log.

## 7. What the simulation shows (descriptive, not yet predictions)

**Ray's default P2C cannot hold up to $\Lambda_{\text{pool}}$ on heterogeneous GPUs**: in the toy example its threshold is about 0.77 $\Lambda_{\text{pool}}$, exactly the upper bound of Lemma R4.
- The cause is **picking only 2 at random out of 15**: the probability that both are 5060s is 63%, and those requests can only go to a 5060.
- It is not because it looks at the request count instead of the work. The review simulated a P2C that "looks at work and probes every time", and the threshold was the same.
- In the same example, SB holds up to $\Lambda_{\text{thr}}$ = 48, about 1.57x that of P2C.
- This only counts as a prediction once recomputed with the measured ν̂ (the baseline of R-P1). The batching behavior of the real system is not processor sharing, so the gap may differ.

## 8. Relation to prior work

- **llm-d `context-length-aware` / `accelerator-capability-aware`**: route by token ranges filled in manually on labels. SB's routing fractions are computed by the LP from measured capacities, with the guarantees of Theorem R1 and Lemma R2.
- **Hurtado-Lange & Maguluri (2004.00538)**: on heterogeneous servers, power-of-d is in general not throughput optimal.
  - Lemma R4 gives a concrete upper bound for power-of-d in our model, which can be computed before running.
  - SB first splits by GPU type and then uses P2C within a type, avoiding this problem (R1').
- **Mitzenmacher (TPDS 2000), LED (2002.08908), DLB (2609.21079)**: theory of stale information and multiple dispatchers.
  - Our part is the effect of Ray Serve's actual caching mechanism (update on send, own completions refresh the timestamp, 10-second invalidation, valid values first) on KV-limited heterogeneous replicas, and how to fix it.
  - Theoretical results are cited directly, not re-proven. DLB's theoretical part still has to be read, to determine how much overlaps.

## 9. Phase 3: the simulator's cache model vs the real Ray Serve (pre-registered 2026-11-24, fixed before running)

**Purpose**: the values for R-P3 and R-P4 are to be computed by `analysis/routesim.py`, whose model of Ray's cache (Sections 1 and 4) was obtained by reading the source. Before using it for predictions, first check this model against the real Ray Serve 2.60 router (research protocol Phase 3: a reimplemented definition must agree with the reference implementation).

**Design** (`serving/stale_exp.py`):
- Same topology as Ray Serve LLM's default app: driver → Ingress ($R$ replicas, each with one router) → MockLLM (15 replicas, Ray's default P2C).
- MockLLM uses the same processor sharing as routesim ($\kappa=1$), with completion times scheduled exactly by timers. So the two sides differ only in the router: one is routesim's model, the other is Ray itself.
- Toy example as in Section 6; $\lambda=0.8\,\Lambda_{\text{P2C}}\approx24.4$; 1200 seconds of model time, the first 200 seconds not counted (same as `test_routesim.py`).
- Settings $(R,T)\in\{(1,10),(8,0),(8,10)\}$. $T$ is set with the Ingress environment variable `RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S`.
- **Time scaled by 4x**: in the real run $\nu$ and $\lambda$ are multiplied by 4, $T$ and durations are divided by 4, and the results are converted back to model time. In the model this conversion is exact; only Ray's own latency (about milliseconds, against a P99 of about 1 second) is not scaled.
- The real run's arrivals use seed 7; the simulation uses seeds 100–104.
- **Validity** conditions (if not met, rerun instead of judging): p99 of the send latency ≤ 0.1 seconds (model time), no failed requests, exactly 12 + 3 replicas by GPU type, and all $R$ routers received requests.

**Pass conditions** (same form as R-P3; the simulated intervals were computed only after this paragraph was fixed):
- **V1**: the real P99 of each setting falls in [0.85 × min, 1.15 × max] over the 5 simulated seeds.
- **V2**: the real P99$(R{=}8,T{=}10)$ / P99$(R{=}8,T{=}0)$ falls in [0.85 × min, 1.15 × max] of the simulated paired ratios.
- **Non-triviality**: the lower end of V2's interval must be > 1, so that the baseline "stale information has no effect" (ratio ≈ 1) fails. Another baseline is "Ray's cache is updated more often than the model", which would bring $T=10$ close to $T=0$ and likewise make V2 fail.
- **Interpretation**:
  - V1 fails for $(1,10)$: the problem is in the mock, the driver or Ray's extra latency, not in the cache model; investigate that first before interpreting the other settings.
  - V2 fails: the cache model is wrong; go back to Phase 1 and fix Sections 1 and 4, and do not use routesim to compute R-P3 and R-P4 until it is fixed.

**Known differences** (disclosed in advance):
- The simulation distributes arrivals to the routers uniformly at random; in the real system the driver's P2C distributes them to the ingress replicas, which is more even than random.
- Ray's probes are asynchronous RPCs (about milliseconds); in the simulation they are instantaneous.

**Results** (2026-11-24, `results/routing_mock/`, Ray 2.60.0, local M2):

| Setting | Real P99 (model seconds) | Simulated interval | V1 |
|---|---|---|---|
| $R=1,T=10$ | 4.62 | [3.28, 5.08] | pass |
| $R=8,T=0$ | 4.68 | [3.31, 5.17] | pass |
| $R=8,T=10$ | 8.57 | [6.61, 9.94] | pass |

- **V2**: ratio 1.83, interval [1.62, 2.36], lower end > 1 (non-trivial) → **pass**.
- All three runs are valid: send-latency p99 ≤ 0.009 seconds (model time), no failures, and every Ingress router's cache timeout equals the configured value.
- **Conclusion**: routesim's model of Ray's cache agrees with the real Ray Serve in this example and can be used to compute R-P3 and R-P4 (still after first calibrating $\kappa$ with measurements).
  With multiple routers the stale cache makes P99 about 1.8x larger, and this is visible on the real Ray Serve as well, not only in simulation.

**First run invalid** (disclosure):
- The first run set the cache timeout through the Ingress's `runtime_env.env_vars`. P99 for $R=8,T=0$ = 8.74, V1 failed, and investigating revealed that the setting had not taken effect:
  - the constant in the replica read the configured value, but the `ReplicaQueueLengthCache` the router actually used was another copy of the module, whose timeout was still 10 seconds (checked with gc inside the Ingress). Why there were two copies was not investigated.
  - A small test with 2 replicas: with the setting not in effect, 35% of decisions at $R=8,T=0$ picked the replica with more requests; after setting the environment variable before `ray.init` it was 1% ($T=10$: 44%).
- Fix: set the environment variable before `ray.init` (inherited by the raylet and all workers), and add "the router's actual cache timeout equals the configured value" to the validity conditions. **Neither the pass conditions nor the simulated intervals were changed**; all three settings were rerun.
- The invalid results are kept in `results/routing_mock/invalid_ttl_not_applied/` and are not used for judgment.
- **Implication for the cluster experiments**: when R-P3 changes the cache timeout on KubeRay, it must be set in the Ray pod's container environment variables (cluster-wide), not only in the deployment's `runtime_env`; and the actual value must be checked as done here.

## 10. After the first sweep (2026-11-25)

Data: `results/profiling/20261124t130112z-sweep-rtx5060/`, `results/profiling/20261124t175624z-sweep-rtx4090/` (research log 2026-11-24, 11-25).

**Cannot compute yet**: the prerequisites of Section 5 (ν̂, κ), P2 of `docs/model_v2_nu.md`, and the routing fractions of R-P1 all require ν̂ to be saturated for every class in the workload (D1).
- Not saturated: for the 5060, the 3 classes with in=128; for the 4090, the 6 classes with in ≤ 512 and (1024, 1024).
- After mapping the Azure conv trace onto the grid (D6), 41% of requests fall in classes unsaturated on the 4090 and 14% in classes unsaturated on the 5060, so they cannot be dropped.

**Supplementary measurements** (D17 in `estimate.py` was fixed before the supplementary measurements: classes present in a later file entirely replace those from earlier files; concurrency levels are not merged across files):

```bash
TARGET=vllm-smoke-4090 GPU=rtx4090 MODE=sweep \
  SWEEP_ARGS="--in-lens 128,512,1024 --out-lens 64,256,1024 --concurrency 128,256,512 --rounds 8" scripts/profile_incluster.sh
TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=sweep \
  SWEEP_ARGS="--in-lens 128 --out-lens 64,256,1024 --concurrency 128,256,512 --rounds 8" scripts/profile_incluster.sh
# afterwards: write the 4090 argument of estimate.py p2 / fractions as <original CSV>,<supplementary CSV>
```

- Concurrency up to 512: `max_num_seqs` = 256, and requests beyond that queue in waiting, so X(512) should be about the same as X(256) (D1 judges saturation). c=128 is measured again so that the two concurrency levels used for the judgment come from the same sweep.
- Time (rough estimate from the X already measured): about 50 minutes for the 4090 and about 35 minutes for the 5060, plus the drain for each point.
- At c=512 the load pod itself may not keep up: check whether `running_max` in `_points.csv` reaches 256 at c ≥ 256, and check the load pod's CPU.

**Lemma R5 (the range of speed ratios bounds the gain from using classes)**

Two GPU types $s,b$. If every class has $r_{\text{lo}}\le\nu_{b,c}/\nu_{s,c}\le r_{\text{hi}}$, then

$$\frac{\Lambda_{\text{thr}}}{\Lambda_{\text{pool}}}\le\frac{N_s+r_{\text{hi}}N_b}{N_s+r_{\text{lo}}N_b}\le\frac{r_{\text{hi}}}{r_{\text{lo}}}$$

*Proof*:
1. When all speed ratios equal a constant $r$ ($\nu_b=r\nu_s$), dividing $b$'s constraint by $r$ and adding it to $s$'s gives $\lambda\sum_cp_c/\nu_{s,c}\le N_s+rN_b$, so $\Lambda_{\text{thr}}\le(N_s+rN_b)/L_s=\Lambda_{\text{pool}}$; and since $\Lambda_{\text{pool}}\le\Lambda_{\text{thr}}$, the two are equal.
2. Both $\Lambda_{\text{thr}}$ and $\Lambda_{\text{pool}}=\sum_gN_g/L_g$ are monotone in $\nu$. Replacing $\nu_b$ by $r_{\text{hi}}\nu_s$ can only increase $\Lambda_{\text{thr}}$, and replacing it by $r_{\text{lo}}\nu_s$ can only decrease $\Lambda_{\text{pool}}$; apply point 1 to both. ∎

- When the router sees only the input length, the merged capacities are used; the merged speed ratio is a weighted harmonic mean of the speed ratios of the output classes, still within $[r_{\text{lo}},r_{\text{hi}}]$, so the lemma still holds.
- `test_upper_bound.py` item 7: no violations in 2000 random instances, and the upper bound is attainable (max ratio/upper bound 1.000).

**Descriptive (not predictions): the 8 classes saturated on both sides**
- The 4090-to-5060 speed ratio (dividing the ν̂ from `estimate.py nu`) lies in 3.375–3.941, $r_{\text{hi}}/r_{\text{lo}}=1.168$.
- If all classes are still in this range after the supplementary measurements, then by R5, $\Lambda_{\text{thr}}/\Lambda_{\text{pool}}\le1.168<1.235$, and **R-P1 is declared indistinguishable from WRR before running** (the non-triviality in Section 5).
- The speed ratios of these 8 classes do not grow with input length (in=1024: 3.94, 3.49; in=3072: 3.80, 3.38, 3.75). P2 is not judged: there is no data yet for in ≤ 512 (judged 2026-11-25: failed, see the status note at the top).
- Meaning: for Qwen2.5-1.5B on these two GPU types, the 4090 is about 3.4–3.9x faster for every class, so comparative advantage is small. It may still be distinguishable from Ray's default P2C: P2C's loss comes from picking only 2 at random out of all replicas (Section 7), and is unrelated to comparative advantage.
- Implication for the contribution claims (for the team to decide): if R-P1 is indistinguishable from WRR, the focus of the router part is "the loss of Ray's default P2C on heterogeneous GPUs and its remedy" and stale state (Sections 4 and 9), not the threshold itself.

**κ (rough estimate, descriptive)**: using X(c=1)/ν̂ (Little's law: at c=1, X = 1/mean latency; Section 5 uses the median, and the official values will be computed by the program after the supplementary measurements).
- 5060 median 0.098 (12 classes, 0.036–0.373), 4090 median 0.084 (8 classes, 0.043–0.243).
- Close to κ = 1/8 in `test_routesim.py`; in that case the P99 ratio of T=10 to T=0 is about 1.3, so the R-P3 effect on the cluster may be smaller than the 1.83 of the toy example in Section 9.

**Cluster network (`research/env_check.md` 2026-11-24; superseded by its 2026-12-03 entry: WireGuard star topology, experiments use hostNetwork on physical IPs)**:
- Pod IPs are unreachable across nodes. The 5060 and the 4090 are on different nodes, so the cluster experiments R-P1 to R-P4 (one deployment's replicas span both GPU types) and KubeRay itself (head and workers across nodes) all have to wait until this is fixed. The cause has not been determined and the administrator needs to look into it (e.g., whether flannel's VXLAN packets between nodes are blocked; this is only a common cause, not verified).
- The kubelet `clusterDNS` on node-29 and node-10 is misconfigured: KubeRay workers by default connect to the head via the head Service's DNS name (KubeRay v1.7.3 `pod.go`: the worker's init container waiting for GCS and `ray start --address` both use the head's FQDN; not tried on the cluster), so workers scheduled onto these two nodes cannot connect. Until this is fixed, Ray pods must specify kube-dns like the load pods do, or avoid these two nodes.

## 11. Token load with multiple routers (extension of HackMD 12/06 2.2 / 2.4, 2026-12-07; simulation only, no cluster experiment)

**Problem**: the `inflight_tokens` of HackMD 2.2 / 2.4 is incremented and decremented by the router itself on send and on completion, without querying the replicas, hence "zero extra latency".
But in Ray Serve every ingress replica (and every proxy) has its own router. When $R$ routers split the traffic evenly, each sees only the $1/R$ it sent itself:

- Own view only (local): the estimate for replica $j$ misses the part sent by others, with expected error $\frac{R-1}{R}L_j$ ($L_j$ = the true in-flight tokens).
  If every router splits traffic the same way, this is an underestimate by the same proportion for all replicas, and P2C's comparison is unaffected; but the gate (2.4) uses absolute values,
  so the $R$ routers admit together, letting in up to $R$ times the budget -- **the gate breaks down with multiple routers**.
- Snapshot only (each replica reports once every $T$ seconds, Ray's `record_routing_stats`, default $T=10$ s): includes all routers, but stale (the κ effect of Section 9).
- Merged (`observe` in `serving/policy.py`): snapshot + own changes since the snapshot. The only remaining error is "the net change by other routers since the snapshot".
  In steady state, under a Poisson approximation, with mean age $T/2$ the standard deviation of the error is about $\sqrt{2\lambda_j\frac{R-1}{R}\cdot\frac{T}{2}}$ (when measuring in token/s, $\lambda_j$ must be multiplied by the number of tokens per request).
  (The "formula above" referred to in R-P5 below is this one, written before running.) This is accurate only when $T$ is much smaller than the residence time: the exact M/G/∞ formula is
  $\mathrm{Var}(a)=2\lambda'\int_0^a P(S>u)\,du$ ($\lambda'=\lambda_j\frac{R-1}{R}$, $a$ = the age of the snapshot), and for large $T$ the variance of the error is bounded by $2\lambda' E[S]$;
  when the number of tokens differs per request, $E[X^2]$ must be used, not the square of the mean number of tokens. (The document originally gave only the approximation; the simulation code `predicted_std` uses the exact formula, and this was added after the 2026-12-07 review pointed out the inconsistency.)
- The own-view-only estimate also makes 2.1's pool load (`pool_util`) underestimated, so the spillover decision is affected as well; P2C's comparison is unaffected only in expectation, and its variance grows.
- Not accounted for: the transfer time from router to replica and the delay of completion callbacks (requests sent before the snapshot time that have not yet reached the replica are undercounted), and clock skew between nodes.

**Predictions to check (R-P5, fixed before running; using `analysis/routesim.py` extended with token load and the three estimates, then confirmed with MockLLM on local Ray Serve)**:
1. With the gate using only the local estimate and $R=4$, the actual in-flight tokens exceed the budget (up to about $R$ times); with the merged estimate they do not exceed 1.2 times the budget.
2. The standard deviation of the merged estimate's error is within ±30% of the formula above ($T$ = 0.5, 1, 2 seconds).

### 11.1 Results (simulation, `analysis/multirouter_sim.py`, 2026-12-07; it uses `serving/policy.py` itself)

Setup: 8 same-type replicas, exponentially distributed service time with mean 2 seconds (independent of load), 320 tokens per request, $R=4$, replicas report every $T$ seconds.

**R-P5.2 (error) passes**: gate off, 2 req/s per replica. The standard deviation of the merged estimate's error is 275 / 385 / 543 tokens ($T$ = 0.5 / 1 / 2 seconds),
while the approximation above gives 277 / 392 / 554, ratio 0.98–0.99 (±30% allowed). Own view only underestimates by 969 tokens on average ($\frac{R-1}{R}\times$ on average 4 requests × 320 = 960);
snapshot only has standard deviation 337 / 498 / 749, larger than merged.
The exact formula (M/G/∞: $\mathrm{Var}(a)=2\lambda'\int_0^a P(S>u)\,du$, printed by the simulation code) gives 266 / 362 / 475, and the measured values are 3–14% larger (possibly because routing uses P2C rather than a random split, so arrivals are not a Poisson split; not investigated).

**R-P5.1 (gate) is only half right**: budget = 4 requests, load 0.8 (R-P5.1 did not specify the statistic or the load when it was written; the conclusion is the same for both statistics below and under two loads):

| Estimate | Max actual in-flight | Time above 1.2x the budget | Wait at the router (mean / p99) |
|---|---|---|---|
| Own view only | budget × 2.5 | 73% | 0 / 0 s |
| Snapshot + own changes | × 3.0 | 63% | 0.003 / 0.08 s |
| Budget sharding (1/R per router, own view only) | × 1.0 | 0% | 0.61 / 5.0 s |
| Omniscient (baseline) | × 1.0 | 0% | 0.05 / 1.0 s |

- "Own view only exceeds the budget" is right (up to about $R$ times); "the merged estimate does not exceed 1.2 times" is **wrong**: when the snapshot shows free room, every router admits based on the same snapshot,
  and they all pile in before the next report (herding). The merged estimate makes **which replica to pick** accurate, but cannot make **whether to admit** safe.
- Budget sharding guarantees not exceeding the budget without any communication, but each router can use only its own share and room cannot be borrowed between routers: the mean wait is 11 times that of the omniscient router.
- **Meaning for HackMD 2.4**: with only one router (`fleet.py`, or Ray Serve with only one ingress replica) the gate can be implemented as specified;
  with multiple routers coordination is needed: a centralized capacity queue (the experimental `CapacityQueueRouter` in Ray 2.60 is this design) or lease-based budgets.
- Limitations: service time independent of load (no continuous-batching slowdown), same-type GPUs, reports delivered instantly.
