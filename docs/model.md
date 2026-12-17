# HeteroServe: Problem, Model, and Predictions (v3)

**v3, 2026-11-25**: rewritten according to the [HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe) (mirrored in the repo as `research/survey_vincentCH.md`). The HackMD is the authoritative definition of the project; this document answers its questions in its order.

- The old version (v2, whose main line was the saturated throughput ν, which ignores the SLO) is kept in [model_v2_nu.md](model_v2_nu.md). The algebraic properties of the LP (the ordering of the three rates, the threshold structure) still hold when the coefficients are replaced by μ, and are reused here (Appendix A); but the conclusions in v2 about "what it is an upper bound of" depend on v2's assumptions A1a and A1b, and do not hold for μ. Its predictions P1–P8 are kept as they were (Appendix B).
- The predictions in Section 6 were fixed **before any μ data existed**, and their criteria will not be changed afterwards.
- The numbers in Sections 0–5 and 7 are all **descriptive**: they are observations from Ivan's smoke test and sweeps (`results/smoke/20261124T085017Z/`, `results/profiling/2026112*-sweep-*`), or are computed from them together with the Azure trace. The v2 predictions judged so far are P1, P2, P5, P6 and P7 (Appendix B); P6 and P7 were measured on 2026-12-14 (`results/profiling/20261214t*`), and Section 7 now reports them. Section 10 has the HackMD 12/06 predictions S1–S3 and their results.


> **Outcomes since this text was written (2026-11-25; updated 2026-12-16).** Sections 0–9 are kept as written before the data; where they say "wait for μ" or "no data yet", the answers are:
> - **μ / SLO capacity**: measured as $C$ per GPU type and bucket on 2026-12-14 (and again 12-15) with the D19 search, which replaces the method of 5.4. Strict ratio 4090 / 5060 = 4.08, 3.59, 4.08, 15.9 for B1–B4. Results and verdicts (S1 fails, S1b, S2 and T4 hold) are in Section 10 and `docs/research_log.md` 2026-12-14 / 12-15.
> - **ν**: all 15 classes saturated on both GPU types on 2026-11-25; ratio 3.37–4.10 (so the Lemma R5 bound in Appendix A is 4.10 / 3.37 = 1.22, not 1.168). P2 failed.
> - **SLO**: the HackMD's p95-per-bucket thresholds, Strict (0.5 s / 50 ms) and Relaxed (1.5 s / 100 ms), are used everywhere (Section 10.1, `estimate.py` D18); the HackMD still calls the standard unconfirmed. `docs/slo_proposal.md` is historical.
> - **Ray Serve's own latency (Q4)**: measured 2026-11-25: TTFT +7 to +38 ms (stream batching on a 50 ms grid), E2E about +4 ms. **GPU power**: measured 2026-11-25 (`analysis/gpu_power.py`).
> - **Factors marked "not used yet" in Section 1** (remaining KV, token-level load, prefix cache): all used by the stage-2 router (`serving/policy.py`); prefix-cache effect measured in stage 2b.
> - **Q3** (routers under the SLO): answered on configuration 4/1 by stage 1.3; **S3** passes on 4/1, 6/3 and 10/1 (lp / weighted = 1.95, 1.21 and 1.95 under Strict); 10/1 replaced 12/1 and 12/3 was not run (deviation in 10.3), so S3 passes with the deviation and is undecided as registered. Q5 is answered only for the request-count objective (`lp_admit*` in 1.3; the token-count and same-fraction variants were not run). Q1 and Q2 are not tested as written. Cross-node networking was bypassed with hostNetwork for the fleet runs but still blocks Ray Serve (`docs/status.md` Blockers).

---

## 0. One-page summary

| HackMD question | Answer | Section |
|---|---|---|
| What goes wrong with a homogeneous scheduler on 12 small + 3 large GPUs? | Even distribution uses only 63–68% of the capacity; with the Ray default router, 63% of requests cannot pick a 4090, capping it at about 80–86%; once the KV of the 8 GB GPUs is full, TTFT reaches 120 seconds. The numbers under the SLO must wait for μ | 2 |
| What should be maximized under the SLO? | Recommendation: **the maximum request rate that can be sustained while every class of requests meets the SLO**. If cost is wanted, use measured power as the price (no assumption needed) | 3 |
| Factors that affect allocation? | Input length goes into the LP; output length goes in only if it can be predicted; queueing, remaining KV, and token load go into real-time rules; the prefix cache cannot be measured with this trace | 4 |
| How to build the LP? | In the spirit of Cauchy: measure "how much each GPU type can sustain under the SLO for each input-length interval" (μ), then solve for the split ratios. Unlike Cauchy, it is measured per class and then assumed to be additive (checked by Q1) | 5 |
| Are there other reference papers? | Mélange is the closest (groups requests by size, measures throughput under the SLO, integer programming); there is also Demystifying | 5.6 |
| Can it still be built with so many parameters? | The LP itself is small (about 10 variables); the hard part is measurement: 2 GPU types × 5 intervals = 10 sets of μ | 5 |
| Only split by input, or is additional design needed? | Two layers: the LP decides what fraction each GPU type gets, and within a GPU type real-time state (queueing, KV) picks which GPU | 5 |
| Is splitting with HAMi into 3 shares reasonable? | Currently it does not look reasonable: total KV is 52% smaller, and the compute is still the same single GPU | 7 |
| Ray Serve's own latency with a small model? | Must be measured: the shortest single-request TTFT on the 5060 is 21 ms, so if Ray's extra hop takes 2 ms or more, it accounts for 10% or more (no data yet) | 8 |
| Is there a structural gap between the two GPU generations in different phases? | The throughput data does not support it: for all 8 measured request classes the 4090 is 3.4–3.9 times faster; under the SLO, we must wait for μ | 2 |

## 1. Problem

**Hardware**: 12 RTX 5060 (8 GB) + 3 RTX 4090 (24 GB), each GPU running a complete copy of the model (Qwen2.5-1.5B-Instruct, vLLM 0.29.0, `gpu_memory_utilization=0.85`).

**Pain point**: the latency perceived by users. Metrics:
- TTFT: first-token latency;
- TPOT: mean interval between subsequent tokens;
- tail latency: P99 of TTFT and TPOT (for reporting; the SLO uses the attainment rate, see below).

**The SLO is a hard constraint, not an objective**:
- A request "meets the SLO" = TTFT ≤ $T_{\text{TTFT}}(L)$ and TPOT ≤ $T_{\text{TPOT}}$, where $L$ is the input length. Failed requests count as not meeting it.
- The attainment rate is computed separately for each class (input-length interval), and every class must be $\ge\alpha$. The router cannot drop requests.
  - Reason: if only the attainment rate over all requests is considered, the router can inflate the number by "not serving long requests" (the counterexample in v2 correction W1).
- The three thresholds are not yet decided; for the proposal see `docs/slo_proposal.md` ($T_{\text{TPOT}}=100$ ms, $T_{\text{TTFT}}(L)=\max(1\,\text{s},L/1536)$, $\alpha=0.9$).

**Mechanism**: read the real-time state of the GPUs, then split traffic according to the ratios computed by linear programming (HackMD: "at what level do we hope to design the mechanism").

## 2. What goes wrong with a homogeneous scheduler (existing data)

The following looks only at throughput (ν), without the SLO yet. In the 8 classes measured to saturation on both GPU types, the 4090 is 3.38–3.94 times faster than the 5060.

| Scheduling method | What happens | Usable capacity |
|---|---|---|
| Even distribution (round-robin) | Each GPU gets 1/15 of the traffic; the 5060s fill up first while the 4090s are still mostly idle | 63–68% |
| Ray Serve default (randomly pick 2 of the 15 replicas, choose the one with the shorter queue) | The probability that both picks are 5060s is $\frac{12}{15}\cdot\frac{11}{14}=63\%$; these requests cannot reach a 4090 | Upper limit 80–86% |
| Speed-weighted, ignoring request length | No waste on average | 100% (by definition) |

"Usable capacity" = the stability threshold of that method / the threshold of speed weighting (v2 Lemma 3, `docs/router.md` Lemma R4; single class, computed at both ends, 3.38 and 3.94).

**The KV of the 8 GB GPUs is another disaster**: the 5060 has only 82,944 tokens of KV (the 4090 has 595,520). At in=3072, out=1024, and concurrency 128, the KV is full and the median TTFT is 120 seconds. A homogeneous scheduler does not know which GPU's KV is nearly full and keeps sending to it.

**Loss under the SLO**: the ratios above are for throughput. How much each scheduling method can sustain under the SLO must be compared with the experiments in Section 6 (Q3) after μ has been measured.

**Discrepancy with the HackMD premise**: the HackMD's starting point is "the two GPU generations have a structural gap in different inference phases". The current throughput data does not support this:
- For the 8 request classes saturated on both sides, the 4090 is 3.4–3.9 times faster than the 5060 in every case; no class is especially suited to the 5060.
- By Lemma R5 in `docs/router.md`, on these 8 classes, "splitting by request length" can sustain at most 1.168 times as much as "speed weighting only". So the throughput loss comes mainly from **not weighting by speed** (table above), not from ignoring request length.
- It may differ under the SLO: the 5060's KV is small, so the TTFT of long requests may exceed the threshold earlier, and the speed ratios of μ may be more spread out than those of ν. We must wait for μ; the non-triviality of Q2 will be computed before running.
- ν has not yet saturated for 7 classes on the 4090 and 3 classes on the 5060, so this is also only a result for some of the classes.

## 3. Optimization objective: what to maximize under the SLO

There is no monetary cost. Three options:

| Option | Question asked | Form | Recommendation |
|---|---|---|---|
| **A. Maximum request rate** (goodput) | With this fixed set of GPUs, how many req/s can be sustained at most while every class of requests meets the SLO? | LP (Section 5) | **Main objective** |
| B. Minimum power | Given traffic λ and meeting the SLO, what is the minimum set of GPUs to turn on, and how many watts are used? | Integer programming (the Demystifying form, with the price replaced by measured watts) | Additional |
| C. Minimum tail latency | Given λ, what is the minimum P99? | Nonlinear, cannot use an LP | Reporting metric only |

- **A** corresponds to Cauchy's goodput (tokens per hour under the SLO). When the load composition is fixed, req/s and token/s differ only by a constant.
- **B** answers the HackMD's "should we assume a price": use measured power, with no need to assume a price. But the current sweeps **did not record power** (the cluster has an exporter, see `research/env_check.md`), so it must be recorded together with the μ measurement. It is also related to KubeRay: unused GPUs can be scaled down by the autoscaler.
- **The team needs to decide between A and B** (Section 9). Both use the same set of μ, so the measurement does not need to be redone.

## 4. Factors that affect allocation

| Factor | How it affects latency (data) | Which layer | Status |
|---|---|---|---|
| Input length (known) | TTFT is roughly proportional to input length: on the 5060 at c=1, 21 ms (128) to 274 ms (3072) | LP classes | The sweep has 5 grid points |
| Output length (unknown) | Determines how long a request occupies the GPU and how large its KV grows; on the 5060 at c=1, TPOT is about 9.3–9.6 ms, almost independent of input length | Into the LP classes only if it can be predicted | How much more can be sustained at most with "perfect knowledge of output length" (`docs/router.md` Proposition R3) needs the capacity for each (input, output): it can be computed after the supplementary ν measurements (for reference); the μ version needs 15 additional sets per GPU type. In the trace, only the two input intervals 128 and 1024 have a clear mix of outputs (table in 5.1), so predicting output length may help only in limited places |
| Number of queued requests | More queueing → longer TTFT; on the 4090 at in=3072/out=64 with high concurrency, running stays at 43 and the rest are all waiting | Real-time rules | The Ray default already looks at it; with multiple routers the value seen is stale: in a local toy example (κ = 1) P99 becomes 1.8 times as large; on the cluster κ is about 0.1, and the effect may be about 1.3 times (`docs/router.md` Sections 9 and 10) |
| Remaining KV | Once KV is full, new requests must queue or get preempted, and TTFT explodes (the 120 seconds in Section 2) | Real-time rules | vLLM `/metrics` has `vllm:kv_cache_usage_perc`; not used yet |
| Token-level load | With the same number of requests, a GPU with more long requests is busier | Real-time rules | Not done yet |
| prefix cache | Repeated prefixes can save prefill | Real-time rules | The Azure trace has only token counts and no text, so it cannot be measured; doing it would require a different dataset |

**Reason for the layering**: the LP handles "how much each GPU type should get on long-term average"; the real-time rules handle "which GPU is less busy at this moment". Real-time factors change too fast; putting them into the LP would only give averages.

**This is a change of scope and needs team agreement** (Section 9): the HackMD says "model the various factors as a linear program", but here only input length goes into the LP.
- Some of them could also be put into the LP. For example, KV capacity can be written as a linear constraint using Little's law: the average KV occupied on each GPU type ≤ capacity.
- But μ already includes the single-class KV effect; whether to add something for mixtures depends on the Q1 result.

## 5. Linear programming model (the Cauchy approach)

### 5.1 Notation

| Symbol | Meaning | Unit |
|---|---|---|
| $g$ | GPU type: 5060, 4090 (Section 7 adds 4090 slices) | |
| $N_g$ | Number of GPUs of GPU type $g$ (12, 3) | GPUs |
| $i$ | Request class = input-length interval (grid points 128 / 512 / 1024 / 2048 / 3072, mapped to the nearest grid point) | |
| $p_i$ | Fraction of all requests that are in class $i$ (Azure conv trace) | |
| $\lambda$ | Total arrival rate | req/s |
| $\mu_{g,i}$ | **SLO capacity**: the maximum arrival rate at which the attainment rate is still $\ge\alpha$ when one GPU of type $g$ receives only Poisson requests of class $i$ | req/s |
| $x_{g,i}$ | Fraction of class $i$ sent to GPU type $g$ | |

Composition of the Azure conv trace (19,366 requests in total, mapped as in D6):

| Input interval $i$ | 128 | 512 | 1024 | 2048 | 3072 |
|---|---|---|---|---|---|
| $p_i$ | 0.141 | 0.263 | 0.428 | 0.057 | 0.111 |
| Fraction of outputs 64 / 256 / 1024 | 0.55 / 0.45 / 0.00 | 0.98 / 0.02 / 0.00 | 0.17 / 0.82 / 0.01 | 0.96 / 0.04 / 0.00 | 0.95 / 0.05 / 0.00 |

### 5.2 Formulation

**Objective A (maximum request rate)**:

$$
\Lambda^*(\mu)=\max_{\lambda,\,y}\ \lambda
$$

$$
\begin{aligned}
&\text{(1)}\quad \textstyle\sum_i y_{g,i}/\mu_{g,i}\le N_g && \forall g &&\text{(SLO capacity budget of each GPU type)}\\
&\text{(2)}\quad \textstyle\sum_g y_{g,i}=\lambda\,p_i && \forall i &&\text{(every class must be served by some GPU type)}\\
&\text{(3)}\quad y_{g,i}\ge0,\quad y_{g,i}=0\ \text{if}\ \mu_{g,i}=0
\end{aligned}
$$

- $y_{g,i}$ (req/s) is the traffic of class $i$ sent to GPU type $g$, and the split ratio is $x_{g,i}=y_{g,i}/(\lambda p_i)$. Writing it in terms of $y$ is what makes it linear ($\lambda x$ is a product of two variables).
- Meaning of (1): if one GPU receives arrival rate $\lambda_i$ of each class, it counts as within the SLO as long as $\sum_i\lambda_i/\mu_{g,i}\le1$ (assumption A-L).
- Size: $2\times5+1=11$ variables and 7 constraints, solved with HiGHS (`solve` in `analysis/upper_bound.py`) in under one second.
- Solving for $y$ and converting it to $x$ gives the split ratios; the router sends requests of class $i$ to GPU type $g$ with probability $x_{g,i}$.

**Objective B (minimum power)**: given $\lambda$, $n_g$ is the number of GPUs to use, and $P^{\text{busy}}_g$, $P^{\text{idle}}_g$ are the average power of one GPU of type $g$ when serving and when idle (W, to be measured).
Unused GPUs still draw idle power (unless the whole node is shut down), so total power = $\sum_g(P^{\text{busy}}_g-P^{\text{idle}}_g)\,n_g$ + constant:

$$
\min_{n,\,x}\ \textstyle\sum_g (P^{\text{busy}}_g-P^{\text{idle}}_g)\,n_g
\quad\text{s.t.}\quad
\sum_i \lambda\,p_i\,x_{g,i}/\mu_{g,i}\le n_g\le N_g,\quad n_g\in\mathbb Z_{\ge0},\quad\text{(2), (3)}
$$

- $\lambda$ is given, so the constraints are linear in $x$.
- With only 2 GPU types, we can directly enumerate the $13\times4$ combinations of $(n_{5060},n_{4090})$ and check feasibility once for each.
- It assumes that power while serving is independent of the load composition; this is an approximation.

### 5.3 Assumptions

- **A-L (SLO capacities add linearly)**: when one GPU receives a Poisson mixed stream with $\sum_i\lambda_i/\mu_{g,i}\le1$, the attainment rate of every class is $\ge\alpha$.
  - **This does not necessarily hold**: the textbook FCFS M/D/1 already has a counterexample (v2 Section 1: at a load of exactly 1, the attainment rate of the long class is only 0.66–0.84). Under continuous batching, a long prefill may also slow down other requests' TPOT.
  - So Q1 in Section 6 checks it first; if it fails, the LP is used only to generate candidate split ratios, and every candidate must be measured (the consequence under Q1 in Section 6).
- **A-S (GPUs of the same type are identical and independent of each other)**: slicing violates this (Section 7).
- **A-R (the router knows only the input length)**: so the classes are input-length intervals; μ is measured directly with "the output composition of that interval in the trace" (5.4), without assuming that different outputs within the same interval can be combined linearly.
- **A-P (Poisson arrivals, classes independent of each other)**: the original arrivals in the trace are bursty. Q2 uses Poisson; the original trace timing is run separately as a descriptive experiment.

### 5.4 Measuring μ (5 sets per GPU type, 10 sets in total)

- One vLLM pod and the load pod are placed on the same node (in-cluster, using `scripts/profile_incluster.sh` like the sweep, `MODE=loadgen`).
- Load for class $i$: input fixed at the grid point, outputs mixed in the proportions of 5.1, for example `loadgen.py --rate R --classes 1024:64:1407,1024:256:6783,1024:1024:94` (weights = request counts in the trace).
- Rates: a geometric grid with ratio 1.1, upward from 0.3 ν̂ (D2: from low to high, take the grid point just before the first rate that fails), 300 seconds per rate; the result is then capped at ν̂ (v2 Section 4, `mu_hat` in `estimate.py`, and D2, D3, D12). If the first grid point already fails, add grid points below it.
- ν̂ is the saturated throughput of each output in the same interval, combined in the proportions of 5.1 (harmonic mean), so the sweep is still needed.
- At low rates, 300 seconds gives few requests, so the attainment rate is inaccurate. The minimum number of requests per rate will be set in the Phase 5 execution plan (before running).
- Rough time estimate: from 0.3 ν̂ to ν̂ is at most 13 rates × 300 seconds ≈ 65 minutes, so 10 sets take at most about 11 hours; the 5060 and the 4090 are on different nodes and can run at the same time, about 5.5 hours.
- **Prerequisites**:
  - The SLO thresholds must be decided first (`docs/slo_proposal.md`);
  - ν̂ must first be re-measured up to saturation (`docs/router.md` Section 10: the three input intervals 128, 512, 1024 on the 4090, and the 128 interval on the 5060).

### 5.5 The two-layer router

1. **GPU-type layer (LP)**: requests of class $i$ choose GPU type $g$ with probability $x_{g,i}$.
2. **GPU layer (real-time rules)**: pick one GPU within the GPU type. Two kinds of real-time state are available:
   - Ray's number of queued requests: probed by the router itself, which has the staleness problem (Section 4);
   - GPU state reported by vLLM (KV usage, number waiting): in Ray 2.60 it can be reported by the replica, and the controller pulls it every 10 seconds (`research/directions.md` Section 2).
   - First use the former for P2C (Ray's approach, but restricted to within a GPU type), and add the latter later.

**Q2 uses uniform random selection within a GPU type**: μ is measured under Poisson arrivals; after a uniform random split, each GPU still receives a Poisson stream (v2 Lemma 2), consistent with how μ is measured. P2C makes arrivals more even, so goodput may be systematically higher than $\Lambda^*$ (1.30 times in the example of v2 correction W2); the P2C version is therefore placed in the descriptive comparison of Q3.

### 5.6 Reference approaches

- **Mélange** (arXiv 2404.14527): groups requests by size, measures the maximum throughput under the SLO for each GPU type and each group, then uses integer programming to decide which GPUs to rent. It is the closest to 5.4's "measure each class separately" (based on the survey in `research/directions.md`; the full text has not been read).
- **Demystifying** (arXiv 2502.00722): uses MILP to decide which GPUs to rent and how to divide each type of work, with no SLO.
- **Cauchy**: directly measures the SLO output of the entire combination, without splitting into classes, so it does not need A-L; but when there are many combinations, they cannot all be measured. We have only 2 GPU types and 5 intervals, so measuring 10 sets separately is enough, at the cost of having to check A-L (Q1).

## 6. Predictions and checks (2026-11-25, fixed before any μ data)

### Q1: SLO capacities add linearly (A-L)

- **Method**: for each GPU type, mix classes 128 and 3072 (outputs in the proportions of 5.1), with **the load split half and half between the two classes** ($\lambda_{128}/\hat\mu_{g,128}=\lambda_{3072}/\hat\mu_{g,3072}$), Poisson. The total load $\rho=\sum_i\lambda_i/\hat\mu_{g,i}$ takes two values, each run for 600 seconds: $\rho=1.0$, $\rho=1.2$.
- **Pass**: at $\rho=1.0$ the attainment rates of both classes are $\ge\alpha-0.05$, **and** at $\rho=1.2$ at least one class is $<\alpha$.
- **Why 1.0**: the LP's optimal solution loads each GPU type up to $\rho=1$.
- **Why 1.2 is needed**: at this point each class uses only 0.6 of its own μ̂, so neither would exceed it on its own; failing is therefore not guaranteed by construction. If everything still meets the SLO at 1.2, the mixture is better than A-L says or μ̂ is underestimated, and the LP would be too conservative.
- **Limitation**: only two classes are tested; the LP solution may mix 3 or more classes on each GPU type.
- **Consequence**: if it fails, A-L does not hold and $\Lambda^*(\mu)$ is only an approximation. The LP is then used to generate candidate split ratios; the goodput of each candidate is measured on the cluster and the best one is taken (Cauchy measures every combination, in the same spirit).
- (Replaces v2's check C1: the classes change from (3072, 64), (128, 1024) to input intervals; the load changes from "by request count" to "half and half by load", and from 0.9 to 1.0; and the 1.2 condition is added. There is no μ data yet.)

### Q2: How accurate is the goodput predicted by the LP

- **Prerequisites**: Q1 passes; the cluster's cross-node network is fixed (Section 8).
- **Method**: 12 + 3 GPUs, the GPU-type layer uses $x^*$ (solved from $\hat\mu$), **uniform random within a GPU type** (5.5), Poisson arrivals, classes according to $p_i$.
  - goodput rate = the maximum rate on the geometric grid with ratio 1.1 at which the attainment rate of **every class** is $\ge\alpha$, 600 seconds per rate (D2, D3, D12).
- **Prediction**: the goodput rate falls within $[0.85,1.05]\times\Lambda^*(\hat\mu)$.
- **Non-triviality**: before running, compute $\Lambda^*(\hat\mu)/\Lambda_{\text{pool}}(\hat\mu)$ ($\Lambda_{\text{pool}}$ = the maximum in the LP when all classes use the same set of ratios; it is only a value within the LP, and how much a class-unaware router can actually sustain under the SLO must be measured, see Q3). When it is $<1.05/0.85=1.235$, the prediction intervals of "class-aware" and "class-unaware" overlap, so Q2 is judged unable to distinguish the two and serves only as an accuracy check. By Section 2, this ratio is ≤ 1.168 on ν; if μ is the same, Q2 is only an accuracy check.

### Q3 (descriptive, not a prediction): comparison of scheduling methods under the SLO

- Under the same conditions as Q2, measure the goodput rate of each of: round-robin, the Ray default, weighting by $\hat\mu$ but class-unaware, and the router of Section 5.5 (both variants: random within a GPU type, and P2C).
- In addition, at the same rate (0.8 times the goodput of the Section 5.5 router), report the P50 and P99 of TTFT and TPOT for each class.
- This is the answer under the SLO to Section 2's "what goes wrong with a homogeneous scheduler". v2 correction W2: the SLO capacity of round-robin cannot be computed by formula (it makes arrivals regular, which is actually better than random), so it is only measured, not predicted.

### Q4 (descriptive): Ray Serve's own latency

- With the same vLLM pod, run once hitting it directly and once through Ray Serve, 200 requests at c=1 for each input interval, and report the difference in median TTFT.

## 7. Is HAMi slicing reasonable

All measurements on one 4090 split into $K=3$ (`gpumem-percentage: 33`, about 8106 MiB per slice); predictions from v2 Section 7.3, open details fixed in `docs/research_log.md` 2026-12-14 before measuring. One run per condition.

- **KV capacity** (P5, 2026-11-24): the KV of a whole 4090 is 595,520 tokens; split into 3 slices, the total is 285,456, **52% less**. Every vLLM pod has a fixed overhead of about 4.26 GiB (weights, CUDA graphs, etc.), so with 3 slices it is paid 3 times. (P5's formula missed by +10.05% against a ±10% threshold → fails; the measured value is used.)
- **Throughput** (P6, 2026-12-14, **passes**): saturated completion rate of the 3 slices loaded at the same time ÷ that of the whole card (both open-loop at 2 × the estimated capacity, seconds 60–240, D7):

  | Class | Whole 4090 | Sum of 3 slices (free) | Ratio | Prediction |
  |---|---|---|---|---|
  | decode-heavy (128, 1024) | 13.62 req/s | 10.59 | **0.778** | ≤ 0.8 |
  | prefill-heavy (3072, 64) | 11.66 req/s | 10.83 | **0.929** | ≥ decode + 0.1 = 0.878 |

  No class exceeds 1.05, so A4 holds and Lemma 4 applies. The loss is much smaller than the rough estimate of 0.56 in v2 7.3, and the decode side is close to its threshold (0.798 when all three slices are counted in their common window; descriptive).
- **Isolation** (P7, 2026-12-14, **fails**): TPOT p50 of a victim slice running (128, 512) at c=1, with the other two slices idle vs fully loaded:

  | Mode | Idle | Loaded | Ratio | Prediction |
  |---|---|---|---|---|
  | free (`gpucores: 0`) | 4.20 ms | 16.98 ms | **4.04** | ≥ 1.5 ✓ |
  | capped (`gpucores: 33`) | 4.20 ms | 16.92 ms | **4.03** | ≤ 1.2 ✗ |

  and capped is not slower than free when idle (4.2024 vs 4.2036 ms; predicted strictly slower ✗). HAMi did apply the limit (`CUDA_DEVICE_SM_LIMIT=33` and `libvgpu.so` inside the pod), but it changed neither latency nor throughput (capped P6, descriptive: 0.781 / 0.930, the same as free). CUDA graphs are not the reason: an exploratory repeat with `--enforce-eager` (research_log.md 2026-12-14) gave free 5.45 → 17.69 ms (3.25×) and capped 5.76 → 17.66 ms (3.07×), so `gpucores=33` still had almost no effect (pre-registered E1 not met). Why the limiter does not engage is untested.
- **Theoretical benefit** (unchanged, not measured; P8 needs the fleet): it makes class-unaware schedulers less affected by the difference between small and large GPUs.
  - Even distribution: v2 Lemma 5.
  - The Ray default P2C as well: for a single class, looking only at throughput, the upper bound rises from 19.1 to 20.1–23.8 (`p2c_bound`; capacity per slice = 1/3 of the whole GPU minus a 0–20% loss, speed ratio 3.375–3.941; descriptive). With the measured loss (slices at 0.78–0.93 of the whole card in total) this range applies.
- **Conclusion**: on this cluster HAMi slicing isolates **memory capacity only**. Slicing costs 52% of the KV cache and 7–22% of the throughput, and a busy neighbour makes a slice about 4× slower per token whether or not the compute cap is set, so a slice is not a stand-in for a physical 5060 when latency matters. It remains a way to "let the default scheduler use the large GPUs without changing the scheduler"; the router of Section 5 already splits traffic by GPU type and does not need it, so the value of slicing has to be compared against that router (P8).

## 8. Measurement caveats

- **Ray Serve's own latency**: the single-request latency of a small model is very short (the shortest TTFT on the 5060 is 21 ms), so if Ray's extra hop takes 2 ms or more, it accounts for 10% or more; there is no data yet (Q4).
- **Load generator**: both sweeps had occasional `ServerDisconnectedError` errors and requests stuck for several seconds up to 10 seconds. In `5bdc954` Ivan changed it to close idle connections after 3 seconds and to cache DNS results permanently, addressing the guess that "a connection already closed by the server was reused"; whether this fixed it must be confirmed in the first measurement before measuring μ, otherwise these requests will be counted as not meeting the SLO.
- **Cluster network**: connecting to pod IPs across nodes does not work; the kubelet `clusterDNS` on node-29 and node-10 is misconfigured (`research/env_check.md`). μ can be measured on a single node; Q2, Q3, and KubeRay itself all have to wait for this to be fixed.
- **The SLO thresholds must be set before looking at latency numbers**: `docs/slo_proposal.md` was written on 11-24, before the data appeared, but the sweep latency numbers have already appeared in the research log. We recommend adopting the proposal as is; if it is changed, state the reason in the research log.

## 9. For the team to decide

1. Objective: A (maximum request rate, recommended) or B (minimum power), or both.
2. SLO thresholds (`docs/slo_proposal.md`). μ has to wait for this.
3. ~~Whether to continue measuring P6 and P7 for HAMi slicing.~~ Measured on 2026-12-14 (Section 7); CUDA graphs ruled out as the reason `gpucores` has no effect (Section 7); still open: what does cause it, and P8.
4. Whether to do output-length prediction: the upper limit in Proposition R3 needs the capacity for each (input, output) (Section 4); in the trace only two intervals have a mix of outputs, so the value may be limited.
5. Scope: the HackMD says "model the various factors as a linear program"; this document puts only input length into the LP and the rest into real-time rules (Section 4). Agree with this split, or also write KV and other factors into the LP.
6. The data does not support "the two GPU generations have a structural gap in different phases" (Section 2). If μ is the same, the project's focus will be "speed weighting + real-time state", rather than splitting traffic by request length.

---

## Appendix A: Results carried over from v2 (proofs in [model_v2_nu.md](model_v2_nu.md))

Below are algebraic properties of the LP: they hold for any given set of coefficients, so they also hold with μ.

But the conclusions in v2 about "what it is an upper bound of" (Lemmas 1, 1b, 3, R4) depend on v2's A1a and A1b, and **do not hold** for μ. For example, in the example of v2 correction W2, round-robin can sustain up to $1.30\times\Lambda^*(\mu)$.

- **Ordering of the three reference rates** (values within the LP, not upper bounds for routers): $\Lambda_{\text{RR}}=N_{\text{tot}}/\max_gL_g\le\Lambda_{\text{pool}}=\sum_gN_g/L_g\le\Lambda^*$, where $L_g=\sum_ip_i/\mu_{g,i}$ (v2 Section 3).
- **Threshold structure for two GPU types** (v2 Theorem 1): sort the classes by $\mu_{4090,i}/\mu_{5060,i}$ in descending order; the optimal solution gives the leading classes entirely to the 4090 and the trailing ones entirely to the 5060, with at most one class split.
- **Merging classes** (v2 Corollary 1): under A-L, when the same interval uses the same set of ratios, the merged μ ≥ the harmonic mean of the μ of each output. A-L is only a sufficient condition, so we can only say ≥. 5.4 measures the merged μ directly precisely to avoid this approximation.
- **The range of speed ratios bounds the gain from class awareness** (`docs/router.md` Lemma R5): when all speed ratios lie in $[r_{\text{lo}},r_{\text{hi}}]$, $\Lambda^*/\Lambda_{\text{pool}}\le r_{\text{hi}}/r_{\text{lo}}$. On ν, the ratio for the 8 classes is 1.168; it must be recomputed on μ.
- **Numerical verification**: `analysis/test_upper_bound.py`.

## Appendix B: Status of the v2 predictions

| Prediction | Content | Status |
|---|---|---|
| P1 | The KV transition point can be computed in advance | 5060 passed; 4090 failed (9 misjudged points: 5 points where prefill compute saturated first, 4 points that were metrics-sampling artifacts) |
| P2 | Comparative advantage increases with input length (ν) | **Failed** (2026-11-25): all 15 classes saturated, r per input interval 3.91, 3.88, 3.51, 3.80, 3.77, not monotone, longest / shortest 0.96 (threshold ≥ 1.2); `results/profiling/20261125t120618z-sweep-rtx4090/p2.txt` |
| P3 | Mixed load follows time sharing (ν) | Not done; Q1 is its version under the SLO |
| C1 | Check before using $\Lambda^*(\mu)$ | Replaced by Q1 |
| P4, P4b | Stability thresholds of round-robin and P2C (ν) | Not done; the comparison under the SLO is answered by Q3 instead |
| P5 | The KV wasted by slicing can be computed in advance | Failed (+10.05%, threshold ±10%); the measured value is used in Section 7 |
| P6 | The throughput loss from slicing is larger for decode-heavy than for prefill-heavy requests | **Passed** (2026-12-14): decode 0.778 ≤ 0.8, prefill 0.929 ≥ 0.878; A4 holds |
| P7 | Isolation (free ≥ 1.5×; capped ≤ 1.2× and slower than free when idle) | **Failed** (2026-12-14): free 4.04×, capped 4.03×, capped idle not slower; `gpucores` had no measurable effect |
| P8 | Effect of slicing on round-robin and P2C in the fleet | Not done (needs 12 × 5060 plus sliced 4090s) |

---

## 10. Alignment with and additions to the HackMD 12/06 plan (2026-12-07, fixed before any C data)

The HackMD 12/06 "implementation and experiment plan" is the official definition of Phases 1 and 2. This section records only what differs from the preceding sections, and the newly added predictions.

### 10.1 Changes in definitions (following the HackMD)

| Item | Preceding sections | HackMD 12/06 (followed from now on) |
|---|---|---|
| SLO | Each request meets the SLO, per-class attainment rate ≥ α | Per bucket, TTFT p95 ≤ $T_1$ **and** TPOT p95 ≤ $T_2$; Strict (0.5 s, 50 ms) and Relaxed (1.5 s, 100 ms), which the HackMD notes are examples |
| Classes | Input 128 / 512 / 1024 / 2048 / 3072 | Buckets B1–B4 (representative values 256 / 768 / 1536 / 3072, `estimate.py` D20) |
| Capacity | $\mu_{g,i}$, geometric grid with ratio 1.1 | $C_{g,i}$, same meaning; the search changes to going up until it fails, then refining with geometric midpoints to 5% (D19); the two SLOs share the same set of measurements |
| LP | Every class must be served | Adds a rejection option (three-way split, `upper_bound.solve_admission`); the HackMD itself has doubts about rejection, so both are run |
| Metrics | goodput rate | Adds goodput (req/s), token goodput (tokens/s), and per-bucket TTFT/TPOT p50/p95/p99 (`fleet_report.py --hackmd`) |

Judging a rate as "passes" additionally requires that the backlog stop growing (D18(b)): just above capacity, the p95 of a short run still passes and only exceeds the threshold after running longer, so looking only at p95 would overestimate capacity.

### 10.2 Why comparative advantage depends on length under the SLO (deadline slack)

(Written 2026-12-07, corrected the same day after an independent review: the definition of utilization, the limits, and monotonicity. All corrections were made before any $C$ data.)

**Observation (descriptive, post hoc analysis, only one run)**: recomputing the 12/03 multi-GPU results (2 × 5060 + 1 × 4090, with the LP solved using ν) under the HackMD's Strict SLO (D18),
the goodput rates are LP = 30, weighted = 18, P2C = 18, RR = 12 req/s; under Relaxed, LP, weighted, and P2C are all 36 (RR 12).
weighted fails at 24 req/s only because of the **TTFT p95** of the 3072 bucket (0.547 s > 0.5 s; 2048 is 0.44 s, which passes); at 30, 2048 also fails.
On ν, the 4090/5060 ratio barely changes with length (3.4–4.1, `P2` fails).
**Two confounded causes**: the LP solved with ν sends all of 128, 512, 2048, 3072 to the 4090, and the 5060 receives only 70% of 1024, so the LP did two things at once:
keeping long requests off the slow GPU (the model below), and having each 5060 serve only a single class (no mixing, see Q1). This data cannot separate the two.
**The SLO thresholds were used for the recomputation only after this data had been seen, so this is only the source of the hypothesis, not evidence.**

**Model**: one GPU of type $g$ receives only Poisson requests of class $i$, with arrival rate $\lambda$. Two quantities are kept separate:
- $s_{g,i}$: the TTFT without queueing (measured at c = 1), which sets the scale of **latency**;
- $\nu_{g,i}$: the saturated throughput, which sets the scale of **capacity**; utilization $\rho=\lambda/\nu_{g,i}$. Under continuous batching $\nu\neq1/s$ (the measured $\nu s$ lies in 0.42–1.13).

Assumption (A-Q): the distribution of TTFT divided by $s_{g,i}$ depends only on $\rho$. Let $q(\rho)=\mathrm{p95}(\text{TTFT}/s_{g,i})-1$ and $h=q^{-1}$ ($h(y)=\sup\{\rho:q(\rho)\le y\}$). TTFT p95 ≤ $D$ is exactly $q(\rho)\le D/s-1$, so

$$
C_{g,i}=\nu_{g,i}\;h\!\left(D/s_{g,i}-1\right),\qquad
r_i=\frac{C_{4090,i}}{C_{5060,i}}=\frac{\nu_{4090,i}}{\nu_{5060,i}}\cdot A_i,\qquad
A_i=\frac{h(D/s_{4090,i}-1)}{h(D/s_{5060,i}-1)}\ \ge 1 .
$$

- $A_i\ge1$: $h$ is increasing, and $s_{5060,i}>s_{4090,i}$.
- Short requests ($s\ll D$): $h$ on both sides is close to the utilization limit, $A_i\to1$, and the ratio returns to the ν ratio.
- The slow GPU's $s_{5060,i}$ approaches $D$: with Poisson arrivals the probability of queueing is $\rho$, and when $\rho<5\%$ the p95 is unaffected by queueing, so $h(0)\approx\rho_0\approx0.05$ (with a fixed service time),
  $C_{5060,i}\to\nu\rho_0$ (**not 0**), and $A_i$ is bounded above (about $1/\rho_0\approx20$; about 12 for M/D/1 with speed ratio 3.8). $C=0$ only when $s_{5060,i}\,(1+q(0))>D$.
- **Monotonicity**: $A$ increasing with $s$ **does not hold in general** — for the exact M/D/1 with $D=0.5$ and speed ratio 1.2, $A$ falls from 1.69 to 1.24 as $s/D$ goes 0.7→0.99 (the review's counterexample).
  Sufficient condition: the elasticity of $h$, $y\,h'(y)/h(y)$, does not increase with $y$ (the M/M/1-type $q(\rho)=c\rho/(1-\rho)$ satisfies it, item 9 in `analysis/test_upper_bound.py`);
  for M/D/1 with speed ratio 3.8 (our GPUs), it is increasing on $s/D\in[0.7,0.99]$.
- 5060 TTFT at c=1: 272 ms for 3072, already 54% of the Strict threshold of 500 ms; about 30 ms for 256. The M/D/1 model with speed ratio 3.8 predicts $r_{B4}/r_{B1}\approx4.1$ under Strict and ≈ 1.25 under Relaxed.

**Limitations**: only TTFT is considered; queueing under continuous batching is not M/G/1; a long prefill also slows down other requests' TPOT (Q1), and TPOT may also cause length-dependent differences,
so the predictions below additionally check "which threshold is broken first".

**Relation to known results**: Mélange (arXiv 2404.14527, abstract) found empirically that "request size, rate, and SLO change which GPU is the most cost-effective".
What this adds: (1) attributing this phenomenon to "the slow GPU's unloaded latency approaching the deadline" and giving it a form; (2) maximizing goodput for a fixed fleet, rather than choosing GPUs and computing cost; (3) an online router (Phase 2).

### 10.3 Predictions (fixed before any $C$ data, criteria not to be changed afterwards; tightened after the 2026-12-07 review, still before the data)

- **S1 (comparative advantage increases with length under Strict)**: under Strict, $r_i=C_{4090,i}/C_{5060,i}$ increases over B1→B4 (each bucket may be up to 5% lower than the previous one), **and** $r_{B4}/r_{B1}\ge2.0$.
  - Non-trivial: on ν the ratios are 3.4–4.1 with longest/shortest 0.96, so the prediction of "ratio independent of length" (≈ 1) would fail; the model predicts about 4.1.
  - When $C_{5060,i}=0$ (D19: fails all the way down to the floor), $r_i=\infty$, which counts as increasing; when both GPU types are 0, that bucket cannot be judged, and S1 is judged as undeterminable.
- **S1b (mechanism)**: for B3 and B4 on the 5060, at the first failing rate under Strict, the reason for failing is the TTFT p95 (not TPOT). If not, the model of 10.2 is not the main cause.
- **S2 (the stricter the threshold, the larger the difference)**: $(r_{B4}/r_{B1})_{\text{Strict}}\ge1.5\times(r_{B4}/r_{B1})_{\text{Relaxed}}$ (the model predicts about 3.3 times).
- **S3 (consequence for planning, the main experiment of Phase 1)**:
  - Configurations: 4090 / 5060 = 1/12, 3/12, 3/6, 1/4, every configuration is run. The plan is solved with the Strict $C$ (`fleet_plan.py --capacity ... --slo strict --nu ...`).
  - Comparison: `lp` (random within a GPU type) vs. `weighted` (speed weighting by **ν**, the plan's `type_weight_source = nu`), at the same rates with the same request sequences.
  - Rate grid: $0.3\times1.1^k$ of the LP's $\Lambda_{\max}$, $k=0,\dots,15$ (0.30–1.25), 3 seeds per point, 180 seconds per run.
  - A rate passes = all 3 seeds pass according to D18 (in every bucket); goodput = D2 (the grid point just before the first failing one; a missing file counts as failing). If weighted already fails at the lowest rate, its goodput is recorded as the lowest rate (conservative).
  - **Pass**: goodput(lp) ≥ 1.2 × goodput(weighted) in all 4 configurations. The grid step is 1.1x, so in practice they must differ by two or more grid points.
  - Non-trivial: under Relaxed, the two tied in the 12/03 results (36 = 36).
  - **Deviation (2026-12-16, before any 10/1 data)**: only 10 5060s exist, so 10/1 replaces 12/1 (same plan structure: the 4090 takes only the longest bucket) and 12/3 is not run (same plan as 4/1 at three times the size; not counted as passing). S3 is reported both as registered (undecided without 12/1 and 12/3) and with the deviation (4/1, 6/3, 10/1). Argument and table: `docs/research_log.md` 2026-12-16.
  - Cost: 16 rates × 2 policies × 3 seeds × about 195 seconds ≈ 5.2 hours per configuration, about 21 hours for 4 configurations. The other policies (rr, p2c, lp_admit, hetero) are run on a coarser grid, as descriptive results.
- **Results (2026-12-14, `docs/research_log.md`)**: Strict $r_i$ = 4.08, 3.59, 4.08, 15.9 (B1→B4), Relaxed 3.88, 3.41, 3.69, 4.71. **S1 fails** on monotonicity (B1→B2 −12% > 5%; $r_{B4}/r_{B1}$ = 3.9 ≥ 2.0 holds); the twin had predicted this failure (5060 B1, B2 fail on TPOT first, the 4090 saturates). **S1b holds** (5060 first failing rate, Strict: B3 TTFT 0.540 s / TPOT 45.8 ms, B4 0.509 s / 17.0 ms). **S2 holds** (3.9 ≥ 1.5 × 1.21; ratio 3.2, model ≈ 3.3). **S3 on 4/1 (2026-12-15)**: Strict goodput lp 36.1 vs weighted 18.5 req/s (1.95 ≥ 1.2), Relaxed tie 39.7 = 39.7. **S3 on 6/3 (2026-12-16)**: Strict lp 81.5 vs weighted 67.3 (1.21 ≥ 1.2, exactly two grid points, no margin), Relaxed tie 89.7 = 89.7. **S3 on 10/1 in place of 12/1 (2026-12-17)**: Strict lp 61.7 vs weighted 31.7 (1.95), Relaxed 74.7 vs 67.9. **S3 as registered: undecided** (12/1, 12/3 not run); **with the deviation (4/1, 6/3, 10/1): passes**.
- **Q5 (descriptive)**: for the three objectives with rejection (request count, token count, same fraction per class), compare goodput (req/s) and token goodput at load ≥ $\Lambda_{\max}$.
  Rejected requests count as failing in D18, so these do not use the S3 criterion.
- Q1 (linear additivity) and Q2 (accuracy of the LP prediction) follow Section 6, with the SLO replaced by the definition in 10.1.
