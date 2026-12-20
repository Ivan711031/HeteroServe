# Research Log

Recorded according to the phases and gates of the research protocol. Each entry states: what was checked, the numbers, and whether it passed. When a later phase overturns an earlier one, we go back to that phase and fix it there, rather than patching it in the later phase.

---

## 2026-11-23 Phase 0: Problem and contribution (draft, pending team agreement)

**Problem**: on an already-fixed heterogeneous cluster (12 × RTX 5060 8 GB + 3 × RTX 4090 24 GB, K8s + HAMi), with one full copy of a small model on each card, answer three questions:
- how much online inference load these cards can sustain;
- how to split the traffic;
- whether off-the-shelf routers are good enough.

The answers are for the cluster administrators and the lab's users, to decide what to deploy and how to deploy it.

**Type of contribution**: new, verified understanding (characterization), plus a small structural result (Theorem 1).

**Contribution statement (draft)**:

> On a fixed cluster made of 8 GB and 24 GB consumer cards:
> 1. predict in advance, and verify, the transition point at which the 8 GB card changes from compute-bound to KV-capacity-bound (P1, predicted only from the `num_gpu_blocks` at startup);
> 2. measure how the comparative advantage of the two GPU types changes with request length (P2), and prove that with two GPU types the optimal static split is a threshold cut by comparative advantage (Theorem 1);
> 3. compare off-the-shelf routers within the framework $\Lambda_{\text{RR}} \le \Lambda_{\text{pool}} \le \Lambda_{\text{thr}}$ (Lemmas 1, 1b, 3);
> 4. quantify the cost of HAMi GPU slicing (cutting a 4090 into vGPUs close to the size of a 5060): KV waste, throughput, isolation; and verify that it gives a capacity benefit only to routers that "split evenly" (Lemmas 4, 5).

(2026-11-23: point 4 was added on the user's instruction: the main body is KubeRay, plus a comparison of HAMi slicing.)

**Comparison with the closest prior work** (all confirmed to exist on arXiv, see `research/literature_survey.md`):
- **Demystifying** (arXiv 2502.00722, ICML '25): solves "which cards to rent" (hardware is a choice), uses datacenter cards plus the RTX 4090 (read the HTML version to confirm it includes the 4090), has no 8 GB card, and does not distinguish static from dynamic routing. So "using consumer cards" by itself is **not** novel.
- **Mélange** (2404.14527): uses an ILP to decide the GPU allocation; it is an offline allocation problem.
- **AIBrix**: an engineering system that routes based on profiling results; it does no characterization.

**Gate status**: **not passed**, waiting for the team (Ivan, vincentCH) to confirm the direction.

## 2026-11-23 Measurement tool audit (part of Phase 3, done first because every direction needs it)

Checked `profiling/sweep.py` against the vLLM v0.32.0 source code:

| Finding | Evidence | Action |
|---|---|---|
| Chunks with empty text are skipped, so TTFT is biased high and TPOT biased low | `vllm/entrypoints/openai/completion/serving.py:373-379`: a chunk is sent whenever there are token_ids, even if the text is empty. On a fake server (first token 0.200 s, ITL 50 ms), the original version measured TTFT 0.256 s, TPOT 39 ms | Count with `return_token_ids` instead |
| When the number of requests is below the concurrency, the concurrency is mislabeled | README parameters 32 requests × c=64: at most 32 in flight at once, yet the CSV labels it 64; on the fake server the c=4 point has only 2 requests | Number of requests = max(requests_per_point, rounds × c); record inflight and phase |
| No server-side metrics or metadata | The proposal requires recording KV usage etc.; the original version does not | `_points.csv`, `_meta.json` |
| p99 computed from 32 samples | — | Print p50/p90 instead |

Self-check: `profiling/test_sweep.py` passes (about 3 seconds). **Not yet verified on real vLLM**; waiting for the smoke test.

## 2026-11-23 Data audit: Azure LLM inference trace 2023

- Source: the official repo Azure/AzurePublicDataset (master), CC-BY, cite Splitwise (ISCA '24). The sha256 is hard-coded in `scripts/fetch_azure_trace.sh`.
- **conv**:
  - 19366 requests, about 1 hour, 5.53 req/s on average.
  - Input p50/p90/p99 = 1020/2734/4142, max 14050; output p50/p90/p99 = 129/424/601.
  - in+out ≤ 4096 for 91.7%.
  - The CV of inter-arrival times is 1.09 (close to Poisson); the busiest 1 minute is 1.53 times the average.
- **code**:
  - 8819 requests, 2.57 req/s.
  - Input p50/p90 = 1469/5188, output p50 = 13 (prefill-heavy).
  - in+out ≤ 4096 for 85.7%.
  - Inter-arrival CV 13.15; the busiest 1 minute is 4.10 times the average (very bursty).
- **Inconsistency**: the official description says the collection date is 2023-11-11, but the file timestamps are 2023-11-16. This does not affect use (only relative time is used); state it as-is when citing.
- **Truncation rule** (set in advance): for requests with in+out > max-model-len, `loadgen.py` truncates the input and keeps the arrival time; the count is recorded in the meta.
  - With max-model-len 4096, 8.3% of conv and 14.3% of code are truncated.
- The 2024 one-week version (code 0.69 GB, conv 1.14 GB) can still be downloaded from the official release; its contents have not been audited yet.

## 2026-11-23 Estimates for choosing the model (not measurements)

`analysis/kv_capacity.py`, util 0.85, other overhead O in three cases, 0.5/1.0/1.5 GiB:

| Model | Weights | 5060 KV (O=0.5 / 1.0 / 1.5) | 4090 KV (O=1.0) |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 2.88 GiB | 127k / 108k / 90k | 618k |
| Qwen2.5-3B-Instruct (README default) | 5.75 GiB | 15k / 0.5k / does not fit | 397k |
| Qwen2.5-3B-Instruct-AWQ | 2.50 GiB | 110k / 95k / 81k | 492k |
| Qwen2.5-7B-Instruct-AWQ | 5.19 GiB | 20k / 11k / 1.5k | 266k |

**Implications**:
- The choice of model almost determines when the 5060 becomes KV-bound (Q1): 3B BF16 is bound from the start and may not even start up; 1.5B or 3B-AWQ becomes bound only at high concurrency and long prompts.
- Recommendation: the smoke test first uses Qwen2.5-1.5B-Instruct, then tries whether 3B BF16 can start up.
- Back out O from the actual `num_gpu_blocks` and correct this table.

## 2026-11-23 Phase 1: Model and derivations

See [model.md](model.md):
- Formulation: an allocation LP on fixed hardware.
- Lemma 1: the stability upper bound $\Lambda_{\text{thr}}$.
- Lemma 2: a static split can achieve $\Lambda_{\text{static}}$, but it is **not** an upper bound for dynamic routers. This corrects the "ideal upper bound" in the proposal.
- Lemma 3: the closed-form solution for round-robin.
- Theorem 1: with two GPU types the structure is a threshold.
- Corollary 1: the condition for splitting by length.
- Predictions P1–P4, with pass conditions and control groups.

**Pending team decision, must be fixed before measuring μ**: $T_{\text{TTFT}}$, $T_{\text{TPOT}}$, $\alpha$.

## 2026-11-23 Phase 2: Verification

- Numerical verification (`analysis/test_upper_bound.py`, seed 0):
  - Theorem 1: on 2000 random two-GPU-type examples, the maximum relative difference between the LP and the threshold solution is 5.2e-14.
  - LP optimality: on 500 examples with 1–4 GPU types, none of the 50 random split ratios per example exceeds the LP.
  - Lemma 3: the formula agrees with direct computation.
- Mutation test: after reversing the sort order in `solve_two_types`, the test fails on example 0 (35.15 vs 26.88), so the test is not vacuous.
- Independent review (2026-11-23, another agent, given only the files and not the conclusions): **4 WRONG, 12 GAP, 8 NIT**. Theorem 1 itself is correct. The key counterexamples were all re-run and confirmed by us:
  - round-robin can sustain 1.528, 1.30 times $\Lambda_{\text{static}}$;
  - under M/D/1, the SLO attainment of the long class is only 0.657;
  - with a 0 capacity, the closed-form solution gives 10.0 while the LP gives 4.444.

| Item | Problem | Action (model.md v2) |
|---|---|---|
| W1 | "SLO-sustainable rate ≤ Λ_thr" is wrong when α<1: the router can drop the hard class | Restrict to "every request eventually completes"; when attainment is computed per class the upper bound is Λ_thr/α; when computed over all requests there is no upper bound (counterexample attached). The project's definition is changed to per-class computation, with no requests dropped |
| W2 | Lemma 3 saying "exactly" for μ is wrong: deterministic round-robin makes arrivals more regular, so the SLO capacity is actually higher | Lemma 3 now covers only stability; Λ_static is renamed the reference rate |
| W3 | The "single input threshold τ" of Corollary 1 is wrong: with several output intervals, each output interval has its own threshold | Changed to: when only the input length is visible, first merge classes (`merge_classes`), then apply Theorem 1 |
| W4 | ρ≥0.8 in P2 is not the same as monotonic; the direction of "only if P2 holds" is also wrong | P2 now checks monotonicity directly (allowing 5% noise) and the effect size; uses the merged ratios; "if" rather than "only if" |
| G1 | A1 only states ≤, but is used as an equality elsewhere | Split into A1a (upper bound) and A1b (achievable); each use states which one |
| G2 | A1-SLO does not hold even for M/D/1 | Marked as a heuristic; added check C1; if it fails, Λ_static is not used |
| G3/G4 | The role of Λ_static; hidden conditions of Lemma 2 | Uniform random (round-robin cannot be used), classes i.i.d., Λ_static>0 |
| G5 | The output length is unknown at routing time | Note added to assumption A3; added `merge_classes` and test 5 |
| G6 | The closed-form solution silently computes a wrong result with a 0 capacity | Theorem 1 allows r∈[0,∞]; `solve_two_types` rejects a 0 capacity outright |
| G7 | The tests miss some errors | Added two-way checks and tests for multi-GPU-type Lemma 3, Λ_pool and merged classes; all 6 mutations are caught (the one that changed only the coefficients was equivalent to the original, so it was changed to also change the bounds) |
| G8 | The mixing method and class combination of P3 are wrong | Each request draws its class independently; use the actually completed class proportions; changed to prefill-heavy + decode-heavy |
| G9 | The measurement method of P4 is undefined; under overload the completion rate of round-robin approaches Λ_pool | Defined "maximum stable arrival rate" (slope of the backlog); control changed to Λ_pool; distinguishability threshold 1.353 |
| G10 | The observed saturation of P1 misses the case "queued at admission, no preemption" | Changed to preemptions>0 ∨ running_max<c |
| G11 | ν̂ is biased low when the concurrency grid does not reach saturation | Added a saturation check (if the last grid point is still more than 5% higher, add grid points); README changed to c up to 128, rounds 8 |
| G12 | Lemma 1 requires the long-run arrival rate of each class to exist | Added assumption A5 |
| NIT | Imprecise Little's law, P2 control, P3 distinguishability threshold 3.09, complexity O(C²), NaN in edge cases, the "cost of ignoring GPU type" wording, μ̂≤ν̂, outdated text | All changed as suggested; added Λ_pool (Lemma 1b) to replace the incorrect "cost of ignoring GPU type" wording |

**New result from the review**: the upper bound of class-blind dynamic routers (P2C, JSQ) is $\Lambda_{\text{pool}}=\sum_g N_g/L_g$ (Lemma 1b), higher than $\Lambda_{\text{RR}}$. This changes the conclusion on HAMi slicing: slicing gives a capacity benefit only to routers that split evenly (Lemmas 4, 5).

**Phase 2 gate: passed**. No unresolved WRONG; every revised statement has a proof, or is marked as an assumption or a reference value.

## 2026-11-23 KubeRay and HAMi slicing: verification record

User instruction: the main body is KubeRay, plus a comparison of HAMi GPU slicing. Everything below was confirmed by reading source code or official files:

- **HAMi v2.9.0** (git tag, `3a006c6`):
  - Resources: `nvidia.com/gpu` (number of physical cards), `nvidia.com/gpumem` (MB), `nvidia.com/gpumem-percentage`, `nvidia.com/gpucores`.
  - When only the whole card's memory is requested and `gpucores` is not set, the admission stage automatically adds `gpucores: 100` (`docs/config.md`).
  - `nvidia.com/use-gputype` is a case-insensitive substring match (`pkg/device/nvidia/device.go:465-469`), so "RTX 4090" matches.
- **HAMi-core** (master `4314e0a`, 2026-11-21):
  - The compute limit is "self-implemented time-sharing".
  - When `GPU_CORE_UTILIZATION_POLICY` is not set, `utilization_switch` in the shared region is initialized to 1, so limits of 1–99 take effect.
  - The version bundled with HAMi 2.9 on the cluster may differ; confirm it during the smoke test.
- **KubeRay v1.7.3** (released 2026-11-23):
  - workerGroupSpecs in the RayCluster CRD has `resources` (Ray logical resources, which override rayStartParams) and `labels`.
  - The CRD's sha256 is hard-coded in `scripts/validate_manifests.py`.
- **Ray 2.60.0** (latest): `ray[llm]` pins `vllm[audio]==0.29.0` (`python/setup.py:390`).
  - Docker Hub has no `rayproject/ray-llm:2.60.0-*`, only `rayproject/ray:2.60.0-py31x-cu12x`.
  - So the image is now based on `vllm/vllm-openai:v0.29.0-x86_64-cu129`, with `ray[serve,llm]==2.60.0` installed on top, and the versions are asserted at build time.
- **vLLM v0.29.0**:
  - There is an `x86_64-cu129` image (2026-09-09); `torch_cuda_arch_list` includes 8.9 and 12.0.
  - Supports `return_token_ids`, `/version`, `vllm:cache_config_info` and the other features `sweep.py` uses.
  - **The default profiling image is therefore changed from v0.32.0 to v0.29.0**, so that profiling and serving use the same vLLM version.
- **Manifest validation**:
  - `scripts/validate_manifests.py` checks the RayCluster and the 5 generated pod YAMLs against the KubeRay CRD schema (strict, no extra fields allowed); all pass.
  - Mutation tests: misspelled field names (`maxReplica`, `nodeSelecter`) and wrong types (`num-gpus: 0`) all fail.
  - Not checked: the values of HAMi resources, whether the images exist, rewrites by the admission webhook.
- **Conflict with the original proposal**: the proposal says "do not install the KubeRay operator". With the main body now KubeRay, the operator and CRD must be installed by the cluster administrator.

**The SLO thresholds (T_TTFT, T_TPOT, α) are still pending a team decision**; they must be fixed before measuring μ.

## 2026-11-23 Phase 5 (partial): analysis code fixed before any data exists

User instruction: first build the "analysis code" and the "scripts for teammates to run on the cluster". There is currently **no measurement data at all**.

**Analysis code** (`analysis/estimate.py`, self-check `analysis/test_estimate.py`):
- Implements the estimation methods of `docs/model.md` Section 4 (ν̂, μ̂, maximum stable rate, saturated completion rate) and the pass conditions of P1–P8 and C1.
- Details not specified in Sections 4 and 5 are fixed as D1–D16, written at the top of `estimate.py`, and not changed afterwards.
- `_meta.json` of `loadgen.py` gets `t0_epoch` (the 0 point of the scheduled times); `kv_bytes_per_token` is factored out of `kv_capacity.py`.
- Self-check: synthetic data with known answers (backlog slope of a FIFO queue, the boundary of P1, P5 computed item by item per Section 7.3, etc.),
  plus actually running `sweep.py` and `loadgen.py` against a fake vLLM server. All 27 mutations (deliberately broken versions) are caught.

**Independent review** (another agent, given only the files and not the conclusions): 2 WRONG, 8 GAP, 1 minor issue, the rest OK. The reviewer also injected 25% HTTP 500 into the fake server and confirmed that failed requests do not make the code fail and that the time base is consistent.

| Item | Problem | Action |
|---|---|---|
| WRONG 1 | When the sweep never hits a failing point, the "maximum stable rate" and μ̂ return the highest rate, which is really only a lower bound. This makes the upper side of P8b and P4b easier to pass | D2: reject when it is only a lower bound; higher rates must be added |
| WRONG 2 | When the maximum concurrency is missing (NaN) or there is only one concurrency, ν̂ is still labeled "saturated"; the places that use ν̂ do not check either | D1: label as saturated only with evidence; added `saturated_nu`, which rejects when not saturated (already used by `p2`) |
| Minor issue | P4 at exactly −15% is judged as failing because of floating-point error, inconsistent with P4b and P8a | Changed to an interval comparison |
| GAP 4 | G in P8 needs the capacity of a slice for every class, but P6 measures only two classes; also, the 5060 and 4090 use the sweep's ν̂ while the slice uses open-loop, and the bias between the two measurement methods directly affects G | D13: all three card types in G use the saturated completion rate; D14: the load of the cluster experiment is fixed as P3's two classes, half each |
| GAP 5 | ν_lin in P3 uses the sweep's ν̂, which differs from how the mixed load is measured (Section 4 actually says the saturated completion rate is "for P3 and P6") | D13: ν_lin also uses the single-class saturated completion rate |
| GAP 6, 7 | Fast-failing requests increase the backlog slope and look unstable, which favors the upper side of P8b and P4b; when the client cannot keep up (large lag), the load actually sent is smaller, which overestimates the stable rate. Neither case was blocked | D12: validity condition = lag p99 ≤ 0.1 seconds and no failures other than timeouts; μ̂, the maximum stable rate and the saturated completion rate reject invalid results |
| GAP 8 | The "indistinguishable" outcome of P8a misses the G ≤ 1/1.353 side (when the slice is much slower than the 5060, G can be below 1) | D15; `docs/model.md` Section 7.3 corrected accordingly |
| GAP 9 | D6 originally used the nearest grid point on a log scale, departing from the literal "closest" in Section 5. On the Azure conv trace, 9.4% of outputs map to a different grid point | Changed back to the literal meaning (linear distance). **Disclosure**: before the change, the reviewer computed the spread for both on a simplified roofline model (log 1.258, linear 1.285, threshold 1.2, both pass). The reason for the change is the literal text, not this number |
| GAP 10 | P5: the number of slices is not checked, and `gpu_memory_utilization` and `cache_dtype` in the JSON are ignored; 33% × 3 = 99%, so the actual GPU memory is about 1% less than M | Check the number of slices and 16-bit KV, take util from the JSON; additionally report a prediction computed from each slice's actual GPU memory (descriptive, not used for judging); `smoke_check.sh` also captures vLLM's `total_gpu_memory`, to confirm the total GPU memory vLLM sees |
| GAP 11 | P7 does not filter for (128, 512), c=1; C1 passes outright for classes that do not appear; `nu` does not check `--rounds 8` | All changed (D11, D16; `nu` now warns) |

The reviewer's counterexample scripts were re-run after the fixes: the original errors all became rejections or correct values.

**Cluster scripts** (`scripts/smoke_all.sh`, `scripts/check_no_cluster_info.sh`, `scripts/smoke_check.sh` extended):
- One command runs the three parts of the smoke test: A. vLLM 0.29 runs on the 5060 / 4090; B. the GPU memory each slice sees when the 4090 is cut into 3; C. whether NetworkPolicy takes effect.
- The verdict for C has two controls: the same namespace must reach vLLM; `PROBE_NS` must reach the API server. When a control does not hold, the result is "undetermined".
- The results record the command, time, git commit, GPU model, driver and GPU memory; IPs and node names are replaced with `<ip>` and `<node>` in the logs, and GPU UUIDs are not recorded. `results/smoke/` is now under version control.
- Verification: ran the full flow with a fake kubectl and a fake vLLM server. The NetworkPolicy outcomes pass, not in effect, and undetermined were all tried. Two problems were fixed along the way: macOS sed aborts the whole script when it meets Chinese text; bash 3.2 treats a full-width character right after a variable as part of the variable name. **Not yet run on the cluster.**

**Phase 5 gate: not passed**. The analysis method is fixed; still missing are the SLO thresholds (T_TTFT, T_TPOT, α, a team decision), and the execution plan and time estimate derived from the measured smoke-test times.

## 2026-11-24 SLO threshold proposal

- `docs/slo_proposal.md`: recommends T_TPOT = 100 ms, T_TTFT(L) = max(1 s, L / 1536 token/s), α = 0.9 (computed separately for each class); the interactive level (0.5 s / 30 ms) and α = 0.99 are only descriptive results. The basis is the MLPerf Llama3.1-8B thresholds (spot-checked against `loadgen/mlperf.conf`), 10 papers, and human reading speed.
- There is no measurement data yet, so this was not chosen based on data. **Pending team decision**; μ is not measured before the decision.

## 2026-11-24 New direction: Phase 0 revision (draft) and Phases 1–2 for the router

User instruction: shape the project so that it demonstrates distributed-systems skills; do direction 1 (heterogeneity-aware router) and direction 2 (multiple routers under stale state) first. The survey of directions and the comparison with prior work are in `research/directions.md`.

**Phase 0 contribution statement revision (draft, pending team agreement)**:
- **New method**: the SB router, which computes split fractions by LP from the measured capacities and uses P2C within a GPU type; implemented as a Ray Serve custom router (`serving/hetero_router.py`).
- **New understanding**:
  - the upper bound of Ray's default P2C on heterogeneous cards (Lemma R4, computable in advance);
  - under Ray's actual caching mechanism, the cost of stale information across multiple routers on KV-bound heterogeneous replicas, and how to fix it.
- **Characterization**: P1, P2, P5–P7 unchanged.
- **Demoted**: Theorem 1 is demoted to a tool, not a main novelty (Demystifying, arXiv 2502.00722, already covers it).
- **Rename**: arXiv 2603.12707 already uses the name HeteroServe.

**Phase 1**: `docs/router.md`. Contents: Ray 2.60's routing mechanism (from reading the source code), the model, Lemmas R0 / R2 / R4, Theorem R1, Conjecture R1', Proposition R3, predictions R-P1–R-P4.

**Phase 2**:
- Simulator `analysis/routesim.py`, checks in `analysis/test_routesim.py` (about 10 seconds):
  - processor sharing matches M/D/1-PS;
  - in the toy example the stability thresholds of RR, WRR, SB+JSW, SB+P2C and P2C all agree with theory;
  - with one router, the effective cached value is always accurate.
- Independent review (another agent, given only the files and not the conclusions): **4 WRONG**, the rest mostly GAP.

| Item | Problem | Action |
|---|---|---|
| W1 | As long as one candidate is in the cache, Ray's P2C chooses only among the cached ones and probes the uncached ones in the background. The simulator originally probed on the spot and then compared, so R-P3 would be underestimated by about 10%; "one router = probe every time" also holds only under the simplified rule | The simulator now follows Ray's rule (confirmed against `request_router.py:1083-1114`); the test now checks "with one router the effective value is always accurate" |
| W2 | "A request entering on a node that has a replica always goes to the local one" does not hold for Ray Serve LLM's default app: the proxy first hands it to the ingress, and the ingress's handle does not do locality routing by default (confirmed `handle_options.py:21`; direct streaming is off by default) | `docs/router.md` Section 1 rewritten; number of routers = number of ingress replicas; `research/directions.md` changed accordingly |
| W3 | The stated reason why P2C cannot reach Λ_pool in the simulation was wrong: it is not that it looks at request counts, but that it picks only 2 out of 15. The review gave the upper bound min_B pool(B)/P(both candidates in B); toy example = 30.55 = 0.768 Λ_pool | Added Lemma R4 (proof: requests whose two candidates are both in B are a Poisson split; apply Lemma 1b to B) and `upper_bound.p2c_bound`; simulation confirms that P2C is stable at 0.9 times the bound and unstable at 1.1 times (the bound is tight) |
| Consequence of W3 | P4b in `docs/model.md` was originally [0.85, 1.05] × Λ_pool. When the 4090 is more than 3.49 times faster than the 5060 it cannot pass, which can be computed in advance | **Corrected before any data exists**: P4b now uses Λ_P2C as the reference; `estimate.p4b` and the tests updated accordingly |
| W4 | Floating-point residue makes the remaining work of an empty replica not 0, which breaks JSW's tie-breaking; this only affects the per-replica load distribution statistics | Reset to zero when a replica empties |
| GAP | Proof sketch of Theorem R1: at full PS speed it can be made strictly equivalent to a central M/G/N FCFS; general A6 requires bounded work; JSW needs the exact remaining work, which the router cannot see | Proof rewritten; JSW marked as an oracle baseline; the implemented version is R1' (conjecture) |
| GAP | The lower bound of R-P2 is too loose (0.633 Λ_thr < Λ_pool, so WRR would also pass) | Use instead the exact value λ_max(x̂), which can be computed in advance |
| GAP | The effect in R-P3 is very sensitive to the per-request rate cap κ (toy: 2.1 times at κ=1, 1.3 times at κ=1/8) | Added κ to the simulator; the numbers for R-P3 and R-P4 are fixed only after κ is calibrated from measurements; if the interval contains 1 it is judged indistinguishable |
| GAP | Work-based P2C is unfairly penalized under caching; arrivals and routing share random numbers; P99 drops unfinished requests; the 0·∞ convention in R0 | Compare work-based P2C only at T=0 or with push; split into two random streams (enabling paired comparison); P99 counts unfinished requests at their lower bound; convention added to R0 |

**Prototype** (engineering preparation before Phase 4, not an experiment):
- `serving/hetero_router.py` with fake replicas (`serving/mock_llm.py`), end-to-end check on local Ray Serve 2.60 (`serving/test_hetero_router.py`): the split follows x exactly.
- Two things found during implementation:
  - `FIFOMixin` cannot be used: it hands the chosen replica to another request;
  - `max_ongoing_requests` of the fake deployment must be set to 10^9 like Ray Serve LLM; otherwise a full replica rejects, and the request is redirected to another GPU type.

**Phase 2 gate (router): passed**. No unresolved WRONG; R1' is marked as a conjecture; the numbers for R-P3 and R-P4 are fixed only after κ is calibrated.

## 2026-11-24: Phase 3 check for direction 2 (pre-registered) and the split-configuration tool

User instruction: before cluster data arrives, (1) use fake replicas to measure the actual impact of stale information with multiple routers, (2) write a tool that turns sweep results into the router's split configuration.

- (1) is defined as a Phase 3 check: routesim's model of Ray's cache vs the real Ray Serve 2.60. The design and the pass conditions V1, V2 are in `docs/router.md` Section 9, **fixed before computing the simulated intervals and before running**.
- MockLLM now shares `Replica` (processor sharing) with routesim; completion times are scheduled with timers, replacing the original check every 2 milliseconds; `test_hetero_router.py` gets a PS check that does not use Ray.
- (2) `analysis/estimate.py fractions`: the sweep's ν̂ → merge outputs with the same input grid point (Corollary 1) → LP → `request_router_kwargs` of `HeteroRouter`; it also prints Λ_thr, Λ_pool, Λ_P2C, Λ_RR, Λ_thr when the output length is known (Proposition R3), and whether R-P1 can be distinguished from WRR and from P2C. Toy example: distinguishable from P2C, **not** from WRR (48 / 39.8 = 1.21 < 1.235).

**(1) Results** (details in `docs/router.md` Section 9):
- The first run was **invalid**: the cache expiry was set through the deployment's `runtime_env`, and the router did not actually pick it up (it was still 10 seconds). This was found while investigating why V1 failed for R8_T0. Changed to setting the environment variable before `ray.init`, and "actual cache expiry = configured value" was added to the validity conditions; the pass conditions and simulated intervals were not changed, and all three settings were re-run.
- Re-run: V1 passes for all three settings (4.62, 4.68, 8.57, in model seconds); the V2 ratio 1.83 ∈ [1.62, 2.36] passes.
- **Phase 3 gate (routesim's cache model): passed**. The numbers for R-P3 and R-P4 are still fixed only after κ is calibrated.
- Process lesson: configured values must be read back and verified during the run, not just by checking whether the environment variable is set. Later cluster experiments (R-P3) do the same.


## 2026-11-24 Smoke test fully passes; P5 fails per its pre-registration

Results: `results/smoke/20261124T085017Z/` (`p5.txt` is the raw output of `estimate.py p5`).

**Smoke test** (vLLM 0.29.0, Qwen2.5-1.5B-Instruct, `gpu_memory_utilization=0.85`):
the 5060, the whole 4090, and the 4090 cut into 3 (free) each pass all 11 checks. NetworkPolicy does not take effect: the `test` namespace can reach vLLM (flannel does not enforce NetworkPolicy).
The FAILs in the first two runs were problems in the check script and Error 804 on the 4090; for how they were handled see `research/env_check.md` and the git log.

| pod | memory.total inside the container | Total seen by vLLM | Weights+non-torch / activations / CUDA graph | KV cache | KV token |
|---|---|---|---|---|---|
| 4090 whole | 24564 MiB | 23.63 GiB | 3.62 / 0.57 / 0.07 GiB | 15.9 GiB | 595,520 |
| 4090 slice ×3 (per slice) | 8106 MiB | 7.92 GiB | 3.62 / 0.57 / 0.07 GiB | 2.54 GiB | 95,152 |
| 5060 | 8151 MiB | 7.52 GiB | 3.62 / 0.55 / 0.10 GiB | 2.22 GiB | 82,944 |

**P5 (pre-registered)**: predicted 259,381, measured 285,456 (sum of the 3 slices), error +10.05%, threshold ±10% → **fails**. It has discriminating power (proportional split = 595,520).

**Post-hoc diagnosis (does not change the verdict)**:
- The fixed overhead of every pod is exactly the same (4.26 GiB), so the assumption "overhead is independent of slice size" holds.
- The difference is in the value of M: the formula uses nvidia-smi's memory.total (24564 MiB = 23.99 GiB), but on the whole card vLLM (CUDA) sees only 23.63 GiB;
  the 0.36 GiB difference is the driver reservation. HAMi slicing instead takes 33% of memory.total directly as the limit (8106 MiB = 7.92 GiB), **without subtracting the driver reservation**.
- Using the CUDA-available amount M = 23.63 GiB instead, the prediction is 282,190, error +1.2%. This input was changed only after seeing the data, so it can serve only as an explanation, not as a pass.
- Derived risk: the HAMi limits of the 3 slices sum to 24318 MiB (23.75 GiB) > the whole card's CUDA-available 23.63 GiB. At 0.85 this is fine (actual use 3 × 6.73 GiB),
  but when `gpu_memory_utilization` is close to 1, the 3 slices fully used at the same time may exceed the physical GPU memory.

**Impact on later work**: if P6, P7 and Lemma 5 use slice capacity, use the measured `num_gpu_blocks`, not the formula.
Whether to write "M = CUDA-available amount" as a new prediction and re-verify it on other models or K values is up to the team.


## 2026-11-24 RTX 5060 closed-loop sweep; P1 (5060) passes

Results: `results/profiling/20261124t130112z-sweep-rtx5060/` (`nu.txt` and `p1.txt` are the raw output of `estimate.py`).
Settings: vLLM 0.29.0, Qwen2.5-1.5B-Instruct, `gpu_memory_utilization=0.85`, `num_gpu_blocks=5184` (82,944 tokens);
in ∈ {128, 512, 1024, 2048, 3072} × out ∈ {64, 256, 1024} × c ∈ {1, 4, 16, 64, 128}, 8 rounds per point, 75 points in total, about 2 hours 57 minutes.
The load pod and vLLM are on the same node (inside the cluster, not through port-forward).

- Requests: 25,919 of 25,920 succeeded; 1 `ServerDisconnectedError` (in=512, out=256, c=1). Counted as a failure per D3, not re-run.
- **P1 (pre-registered): passes**. Accuracy 75/75 = 100%, no misjudged points; the best control [c ≥ c0] reaches 86.7% (< 90%), so it has discriminating power.
- **ν̂**: of the 15 (in, out) pairs, 12 are saturated; the 3 pairs with in=128 are still not saturated at c=128 (labeled unsaturated, unusable per D1).
  To fill this in, the concurrency for in=128 must go up to 256 (= `max_num_seqs`).
- Descriptive observations (not predictions, not used for judging):
  - At c=1, TPOT is about 9.3–9.6 ms, almost independent of input length; TTFT goes from 21 ms (in=128) to 274 ms (in=3072), roughly proportional to input length.
  - With short outputs and high concurrency, TPOT is pushed up a lot by prefill (in=1024, out=64, c=128: 129 ms), while long outputs are actually lower (out=1024: 26 ms).
  - Once KV is full, TTFT explodes: TTFT p50 for in=3072, out=1024, c=128 = 120 s.


## 2026-11-25 RTX 4090 (whole card) closed-loop sweep; P1 (4090) fails per its pre-registration

Results: `results/profiling/20261124t175624z-sweep-rtx4090/` (`nu.txt` and `p1.txt` are the raw output). Settings are the same as for the 5060;
`num_gpu_blocks=37220` (595,520 tokens). 75 points, about 59 minutes. The load pod and vLLM are on the same node.

- Requests: 25,918 of 25,920 succeeded; 2 `ServerDisconnectedError`, both at c=1 (in=1024/out=64, in=3072/out=64).
- **P1 (pre-registered): fails**. Accuracy 66/75 = 88% (threshold 90%); the 9 misjudged points are not all near the boundary; the control is also 88%.
  - Within this sweep range, the formula predicts that **no point at all** fills KV (max 128 × 256 = 32,768 blocks < 37,220); measured KV peaks at 0.86, with no preemption.
    So all 9 misjudgments are "predicted unsaturated, observed saturated", and the observed saturation all comes from `running_max < c`.
- **Post-hoc diagnosis (does not change the verdict)**: the 9 points fall into two kinds.
  1. Measurement artifacts (4 points: in=128/out=64 c=16, c=64; in=512/out=64 c=64; in=2048/out=64 c=4): the points are very short (4–11 seconds),
     metrics are sampled once every 1 second, and the sampling of `running_max` misses the true peak. Among these, in=128/out=64 c=16 also has 12 requests whose TTFT stalled for about 10.3 seconds (other requests: 16 ms),
     cause not yet found; the ν̂ of this point is not trustworthy (12.1 req/s, versus 11.9 at c=4 and 133 at c=64).
  2. Compute (prefill) saturation rather than KV saturation (5 points: out=64, in ≥ 1024, high concurrency): KV is only about 22% used, but many requests are waiting.
     For example, for in=3072/out=64, running stays at 43 for both c=64 and c=128: completion rate 11.7 req/s × about 3.6 seconds of decode per request ≈ 42 (Little's law),
     i.e. the prefill speed determines how many requests are decoding at the same time, and the remaining requests queue in waiting.
  - P1's observed definition uses `running_max < c` to cover "queued at admission because KV is insufficient" (review G10), but on the 4090 this term is mainly triggered by prefill queueing, so it measures something else.
    This problem does not appear on the 5060, because KV runs out before compute does (for example in=2048/out=64, running 39 × 132 blocks ≈ 5,148 ≈ 5,184).
- **ν̂**: 8 of the 15 pairs are saturated; 7 pairs (all of in ≤ 512, and in=1024/out=1024) are still not saturated at c=128 and cannot be used.
- **Load generator problems (in both sweeps)**: occasional `ServerDisconnectedError` at c=1 (3 times in total), and a few requests stalling for several seconds up to 10 seconds.
  Guess: aiohttp reuses an idle keep-alive connection that the server has already closed; not yet verified. This must be sorted out before later experiments.
- Impact on later work: to test the KV transition point on the 4090, the concurrency must exceed `max_num_seqs`=256 before KV can be filled (at in+out=4096 it needs c > 145),
  which needs a separate design (raise `max_num_seqs` or use longer requests); whether to split "observed saturation" into a KV kind and a compute kind is up to the team, and P1 cannot be changed retroactively.


## 2026-11-25 Impact of the sweeps on the router part

Per `docs/router.md` Section 10. No new measurements; only Ivan's two sweeps are used.

- **The prerequisites of Section 5 cannot be done yet**: ν̂ is unsaturated for 7 classes on the 4090 and 3 classes on the 5060 (D1), and 41% / 14% of the Azure conv trace's requests fall into these classes.
  P2, the split fractions of R-P1, and the values of R-P3 / R-P4 are all blocked on this. The commands for the follow-up measurements are in Section 10 (concurrency 128, 256, 512).
- **D17 (fixed before the follow-up measurements)**: when one GPU type has several sweeps, the classes present in a later file entirely replace those in earlier ones; p2 and fractions in `estimate.py` accept comma-separated files. Tested in `test_estimate.py`.
- **Lemma R5 (new, proven)**: when the speed ratios of the two GPU types all lie in $[r_{\text{lo}},r_{\text{hi}}]$, $\Lambda_{\text{thr}}/\Lambda_{\text{pool}}\le r_{\text{hi}}/r_{\text{lo}}$.
  Item 7 of `test_upper_bound.py`: no violation in 2000 random examples; the bound is tight.
- **Descriptive**: for the 8 classes saturated on both sides, the speed ratios are 3.375–3.941 (ratio 1.168 < 1.235). If they remain in this range after the follow-up measurements, R-P1 vs WRR is judged indistinguishable before running.
  P2 is not judged (no data for in ≤ 512).
- Rough estimate of κ (descriptive): 5060 about 0.10, 4090 about 0.08, close to the toy example's κ = 1/8; the effect in R-P3 may be smaller than 1.83.
- Cluster network: cross-node pod IPs are unreachable and clusterDNS is misconfigured on two nodes, which blocks KubeRay itself and all cross-GPU-type routing experiments.
  KubeRay v1.7.3 workers connect to the GCS using the head's FQDN (confirmed by reading `pod.go`). The administrator must be asked to fix this.



## 2026-11-25 vincentCH's 11/24 notes: Phase 0 reopened

HackMD updated (`research/survey_vincentCH.md` re-captured). **HackMD is the correct definition of the project**: the SLO is a hard constraint, and the LP coefficients, as in Cauchy, are measured empirically as "how much can be sustained under the SLO".
The repo misunderstood this: the main line of `docs/model.md` is the SLO-agnostic saturated throughput ν, with the SLO version (μ) only as a reference. From now on, when the repo conflicts with HackMD, HackMD wins and the repo is changed.

- Per the research process, this means Phase 0 (problem and contribution) has been overturned; we go back to Phase 0 rather than patching the original main line.
- Response and recommendations: `research/notes_1124_response.md`. Recommend changing the main objective to "maximum request rate under the SLO" (LP coefficients μ̂); waiting for the team to decide the objective and the SLO thresholds.
- What already exists is still usable: the LP code (switched to μ), `mu_hat`, P5 (answers the HAMi slicing question), the loss of Ray's default router on 12 + 3, the stale-state experiment (the queue-count factor).
- Until the team decides, no new ν-related derivations or predictions are added.


## 2026-11-25 model.md rewritten per HackMD (v3); Phase 1 rewritten, Phase 2 review

- The old version is renamed and kept as `docs/model_v2_nu.md` (text unchanged, only a "superseded" note added). All references to old sections now point to it.
- The new `docs/model.md` v3 follows HackMD's order of questions:
  - main objective: maximum request rate under the SLO (recommended), or measured power as the cost;
  - the LP coefficients become the SLO capacity μ, measured per input-length interval (5 per GPU type);
  - a two-level router;
  - Q1 (A-L check) and Q2 (goodput predicted by the LP) are fixed in advance; Q3 and Q4 are descriptive.
- **Independent review** (another agent, checking against HackMD and the raw data): 3 WRONG, 6 GAP, 4 NIT. Committed only after all were fixed:
  - WRONG:
    - Appendix A originally said all of v2's derivations hold with μ substituted. Changed to: only the LP's algebraic properties hold; "whose upper bound it is" does not hold; the merged μ can only be said to be ≥ the harmonic mean.
    - Slicing was originally said to have the "only benefit" of helping even splitting. In fact it also raises the upper bound of Ray's default P2C (checked: 19.1 → 20.1–23.8).
    - The opening originally said "everything not marked descriptive has been judged". Changed to: the numbers in Sections 0–5 and 7 are all descriptive.
  - GAP:
    - Q2 originally used P2C within a GPU type, which is systematically above Λ* (v2 W2); changed to uniform random.
    - Q1 changed to "half the load each", total load 1.0 and 1.2, with an explanation of why it does not hold by construction.
    - The measurement of μ changed to go from low to high (D2), listing that ν̂ must first be measured further, and the time was re-estimated.
    - Proposition R3 needs the capacity of every (in, out).
    - There is no power data yet; idle power must be included.
    - Added HackMD's change of scope (only input length goes into the LP), the other referenced papers, and "the data does not support a structural gap between the two card generations".
  - NIT:
    - the LP is now written in y (λx is bilinear);
    - the effect of κ on the 1.8 times factor;
    - the misjudged points of P1 are of two kinds;
    - the premise behind Ray's share of the latency.
- **Phase 2 gate: no unfixed WRONG**. Q1 and Q2 are fixed before any μ data. μ still waits for the SLO thresholds and the follow-up ν̂ measurements.

## 2026-11-25 Two connection problems in the load generator: cause found and fixed

Both sweeps had sporadic stalled requests (all in the ramp) and `ServerDisconnectedError` (3 times in total, all at c=1). The fix is in commit 5bdc954 (`make_connector()` in `profiling/sweep.py`, shared by `loadgen.py`).

1. **New connections stall on DNS**
   - Evidence: the 12 stalled requests at 4090 in=128/out=64 c=16 are exactly connections 4–15, the ones opened beyond the previous point (c=4); all stalled for about 10.3 seconds (= 2 × the 5-second resolver timeout).
     aiohttp issues concurrent lookups of the same name only once, so the 12 requests all waited on the same lookup.
   - With one pod each on node-29 and node-10, 16 concurrent lookups per wave, 960 in total: p50 0.27–0.95 seconds, 1–31 lookups over 5 seconds (node-10 worst, longest 15.3 seconds).
   - aiohttp's default DNS cache is 10 seconds and every sweep point is longer than 10 seconds, so whenever the concurrency grows and new connections must be opened, DNS is looked up again.
     Local count: concurrency 4 → 16 → 64 with 12 seconds idle in between: the old setting does 3 lookups, the new setting (`ttl_dns_cache=None`) does 1.
   - Note: TTFT over 5 seconds in the ramp phase is not necessarily this problem. For example, the 5–6 seconds at 5060 in=1024 c=64 is real queueing from 64 1024-token prefills arriving at once, and it remains after the fix.
2. **Reusing a keep-alive connection that the server is closing**
   - vLLM (uvicorn) closes a connection after 5 seconds idle; aiohttp by default reuses connections for up to 15 seconds, and the connection pool is first-in-first-out (takes the one idle longest first).
     When c=1 follows c=128, it uses up the old connections left by c=128 one by one, and at about 5 seconds it hits exactly the one the server is closing.
   - The times of the 3 failures (request index × per-request duration) are all at about 4.6–4.9 seconds, and the previous point was c=128 in every case.
   - Local reproduction (time scaled down 10 times: server 0.5 seconds, 150 trials): with the old setting 41 of 6,476 requests failed (connection reset); with the client idle limit set to 0.6 times the server's, 0.
     After the fix the client drops a connection after 3 seconds idle.
3. **Cluster verification**: `results/profiling/20261125t080636z-sweep-rtx5060-connfix/` (node-29, in=128 → 1024 → 128, out=64, c=1–128,
   including two c=128 → c=1 transitions): all 5,184 requests succeeded; at the points shared with the old sweep, TTFT and TPOT are almost identical.
   Limitation: the most obvious DNS stall originally happened on node-10 (slower DNS); this time it was verified only on node-29.
   (The git field in this run.log is the old git record on the cluster host; the actual code is 5bdc954, synced with rsync.)

**Impact on existing data**: the affected requests are all in the ramp phase, so the steady TTFT / TPOT statistics are unaffected. But a point's wall time (ν̂) and `running_max` are affected;
the ν̂ of 4090 in=128/out=64 c=16 is not trustworthy. Whether to re-run is up to the team; all later 4090 sweeps use the fixed version.


## 2026-11-25 Follow-up ν̂ measurements done (all saturated), P2 fails per its pre-registration; GPU power; Q4 Ray Serve latency

Code: `analysis/gpu_power.py` (new), `scripts/q4_ray_overhead.sh` and `k8s/q4/ray-serve-pod.yaml.tmpl` (new);
the load pod now waits for `/v1/models` (Ray Serve's OpenAI app does not necessarily have `/health`).
All sweeps use the fixed load generator (5bdc954); the load pod and the pod under test are on the same node.
(The git field in the cluster host's `run.log` is the old git record on the server; the code is synced with rsync, and this commit is authoritative.)

### Follow-up ν̂ measurements (the commands in `docs/router.md` Section 10, run as-is)

Results: `results/profiling/20261125t120618z-sweep-rtx4090/`, `results/profiling/20261125t120748z-sweep-rtx5060/`;
ν̂ after D17 merging: `results/profiling/20261125t120618z-sweep-rtx4090/nu_merged_both_gpus.txt`.

- All 86,016 requests succeeded, including 64,512 on node-10 (originally the node with the slowest DNS) → the connection fix also holds on node-10.
- At c ≥ 256, `running_max` always reaches 256 (= `max_num_seqs`), except for 4090 in=512/out=64 (238–239) and in=1024/out=64 (125, prefill bottleneck); the load pod keeps up.
- **All 15 classes are saturated on both GPU types** (D1). The 4090 / 5060 ν̂ ratio is 3.37–4.10.
- **P2 (v2's pre-registration): fails** (`p2.txt`). After trace merging, r for each input interval = 3.91, 3.88, 3.51, 3.80, 3.77: not monotonic, longest / shortest = 0.96 (threshold ≥ 1.2).
  Consistent with `docs/model.md` v3 Section 2: "the throughput data does not support a structural gap between the two card generations in different phases".

### GPU power (descriptive; for HackMD objective B)

`analysis/gpu_power.py` queries power from the cluster host's Prometheus (`nvidia_smi_power_draw_watts`, every 2 seconds) over the time window of each sweep point.
GPUs are identified by UUID (the exporter is scraped through a NodePort, so `instance` does not indicate the node the GPU is on); UUIDs are not written to the result files.
Results: `power_<gpu>.csv` in the two full-sweep directories.

- At full load: 5060 about 104–119 W, 4090 about 370–447 W. Idle (model loaded): 5060 23 W, 4090 11 W.
- **Energy per request is about the same on both GPU types**: at c=128, the 4090 / 5060 ratio of J/request = 0.77–1.36 (15 classes). The 4090 is about 3.5–4 times faster, but its power is also about 3.5–4 times higher.
  For long outputs (out=1024) the 4090 saves 10–23%; for short outputs with long inputs, the results go both ways.
- Limitations: short points have only 2–3 samples (one every 2 seconds), which is unreliable; the 4090 short-input points at c=128 were not yet saturated at the time; some 5060 points have preemption (the energy wasted on recomputation is included).
  This means the answer to objective B (fewest watts) depends mainly on the SLO and idle power, not on energy per request.

### Q4: Ray Serve's own latency (descriptive)

Results: `results/profiling/20261125t125538z-sweep-rtx5060-direct/`, `results/profiling/20261125t130849z-sweep-rtx5060-rayserve/`.
node-29 (5060), the same image, vLLM 0.29.0, Ray 2.60.0 (`ray[serve,llm]`, installed at startup, version confirmed), the same engine parameters;
c=1, out=64, 200 requests per input interval (198 steady), 0 failures on both sides.

| Input | TTFT p50 direct | Through Ray Serve | Difference (95% bootstrap CI) | TPOT p50 difference | E2E p50 difference |
|---|---|---|---|---|---|
| 128 | 21.1 ms | 57.6 ms | +36.5 [+36.3, +36.7] | −0.52 ms | +3.8 ms |
| 512 | 50.4 ms | 57.7 ms | +7.3 [+7.1, +7.5] | −0.05 ms | +4.6 ms |
| 1024 | 91.1 ms | 108.6 ms | +17.6 [+17.3, +17.8] | −0.21 ms | +4.3 ms |
| 2048 | 176.0 ms | 209.1 ms | +33.1 [+32.9, +33.5] | −0.47 ms | +3.8 ms |
| 3072 | 272.4 ms | 310.1 ms | +37.7 [+37.4, +38.0] | −0.53 ms | +4.0 ms |

- TTFT through Ray Serve falls on a grid of about 50 ms (57.6, 57.7, 108.6, 209.1, 310.1 ms), yet E2E is only about 4 ms more, and TPOT actually gets smaller.
  Interpretation (not verified): Ray Serve LLM batches the streamed tokens and sends them about once every 50 ms, so the first token waits until the next batching point (at most about 50 ms late);
  the fixed extra latency is about 4 ms. The smaller TPOT is a measurement artifact caused by the batching (later tokens arrive in batches).
- Impact on the SLO: the interactive-level TTFT threshold is 0.5 s, so being up to 50 ms late takes 10% of it; short-input TTFT goes from 21 ms to 58 ms.
  When measuring μ later, decide whether to hit vLLM directly or go through Ray Serve; the two have different TTFT distributions.
- Next step (recommended): set Ray Serve LLM's streaming batching interval to 0 or a smaller value and measure again, to confirm the interpretation above.

## 2026-12-03 First multi-card split comparison: baseline vs LP split (2 × 5060 + 1 × 4090)

Results: `results/fleet/20261203t063125z-fleet/` (`summary.csv`, the per-request CSV of each run). Code: `profiling/fleet.py` (load generator and router in one),
`analysis/fleet_plan.py` (solves the LP with ν̂), `analysis/fleet_report.py`, `scripts/fleet_compare.sh`.

**Differences from docs/model.md (a simplified version of Q3, not Q2)**:
- The LP is solved with the saturated throughput ν̂ (`nu_merged_both_gpus.txt`), not the SLO capacity μ (μ has not been measured yet).
- The SLO temporarily uses proposal A from `docs/slo_proposal.md` (TTFT ≤ max(1 s, L/1536), TPOT ≤ 100 ms, α = 0.9); **the team has not decided yet**.
- The router is inside the load generator (it decides before sending), not through Ray Serve; vLLM and the load pod both use hostNetwork and connect to the nodes' physical IPs (see research/env_check.md 2026-12-03).
- Each (policy, rate) is run only once, for 180 seconds; at the same rate, the four policies get the same request sequence (the same seed), and the order of the policies rotates with the rate.

Setup: 5060 × 2 (node-30, node-31), 4090 × 1 (node-10), load pod on node-11 (CPU only). Poisson,
classes = the input-length and output composition of the Azure conv trace (docs/model.md 5.1). Rates 12–42 req/s, step 6.

Predictions on ν̂ (the bounds in `plan.json`): Λ_RR = 21.8, Λ_pool = 41.1, Λ* = 41.7 req/s.
LP solution: 70% of input 1024 goes to the 5060s, everything else to the 4090; weighted is random by GPU-type speed (the 4090 gets 65%).

| Policy | goodput (highest measured rate at which every input length attains ≥ 0.9) | Worst-class attainment at 36 req/s | 36 req/s TTFT p99 | 36 req/s TPOT p99 |
|---|---|---|---|---|
| rr (baseline) | **18** (0.41 at 24) | 0.33 | 94.9 s | 99.7 ms |
| weighted | 36 (0.09 at 42) | 0.991 | 0.89 s | 79.4 ms |
| lp | 36 (0.16 at 42) | 0.971 | 1.15 s | 51.3 ms |
| p2c (real-time exact request counts) | 36 (0.33 at 42) | 0.979 | 1.32 s | 84.4 ms |

- **round-robin collapses between 18 and 24**, consistent with the prediction Λ_RR = 21.8; the other three collapse between 36 and 42, consistent with Λ_pool ≈ Λ* ≈ 41 (capacity under the SLO is somewhat lower than ν).
  So "looking at GPU type" is worth about 2 times; "looking at request length" (LP vs weighted) shows **no visible difference** on this grid, consistent with the prediction of only a 1.4% difference on ν.
- LP has the best TPOT tail (p99 51 ms at 36, weighted 79 ms): the 5060s receive only 1024 requests, so no long prefill gets interleaved;
  but its TTFT tail is worse (the 4090 receives all the long inputs). This is a descriptive observation, from a single run.
- The two 5060s differ: at 36 req/s under the same policy, their attainment differs by as much as 0.92 vs 1.00 (LP) and 0.97 vs 1.00 (weighted). Cause not investigated.
- 42 req/s already exceeds the capacity of every policy; under p2c the 4090 still has 0.55 (the excess requests are left on the 5060s, so the 4090 is not overloaded).
- Limitations: one run per point, 180 seconds; the grid is too coarse (nothing measured between 36 and 42); the LP is solved with ν rather than μ; a provisional SLO.

Next step (recommended): densify the grid between 33–42 and repeat each point 3 times (different seeds), to be able to tell weighted, lp and p2c apart; the version with all 12 + 3 cards needs 13 nodes.

## 2026-12-07 Aligning with the HackMD 12/06 plan: measurement tools for stage 1, routing policies for stage 2

The HackMD 12/06 "implementation and experiment plan" is the official definition of stages 1 and 2; the item-by-item comparison is in `docs/status.md`.

**Phase 0 (prior work)**: Mélange (arXiv 2404.14527, abstract read) already found empirically that "request size, rate and SLO change which GPU is most cost-effective",
so "under an SLO, heterogeneity depends on length" is not a new finding. What we claim here is the mechanism (10.2), predictions fixed before measurement (S1–S3), the goodput of a fixed fleet, and online routing.
Ray 2.60 has the built-in `KVAwareRouter` (Dynamo) and `PrefixCacheAffinityRouter`, which already cover the homogeneous versions of HackMD 2.2 and 2.3 scenario A (`docs/status.md`).

**Phase 1 (fixed, no C data yet)**:
- `analysis/estimate.py` D18–D20: HackMD's p95 SLO, capacity search, length buckets.
  The stability criterion of D18(b) was changed once on the day it was fixed: when checking only slope > 1% of the rate, 20-second measurements on the emulator judged Poisson fluctuations as unstable
  (judged as failing even though latency did not rise); it was changed to also require the slope to be significant (> 3 times the AR(1)-corrected standard error). This was found on the emulator; there is no cluster data yet.
- `docs/model.md` 10.2, the deadline-slack model, and 10.3, predictions S1–S3; `docs/router.md` Section 11, the multi-router R-P5.
- Numerical checks: `analysis/test_upper_bound.py` item 8 (three-way split, 300 cases), item 9 (A(s) of 10.2, 2000 parameter sets).

**Descriptive (post hoc)**: recomputing the 12/03 multi-card results with HackMD's SLO (`fleet_report.py --hackmd`): under Strict the goodput rates are
LP 30, weighted 18, P2C 18, RR 12; under Relaxed, LP, weighted and P2C are all 36. weighted fails at 24 because of the TTFT p95 of the 2048 and 3072 buckets.
The thresholds were applied only after seeing the data, so this serves only as a source of hypotheses for 10.2.

**Code (all with checks that need no GPU)**:
- `profiling/capacity.py` (`scripts/profile_incluster.sh MODE=capacity`); `analysis/fleet_plan.py --capacity`;
  `profiling/fleet.py` adds `lp_admit`, `--intra`, `hetero`; `scripts/fleet_compare.sh` adds `LOADS`, `SEEDS` and the new policy names.
- `serving/policy.py`: the stage-2 policies (`serving/test_policy.py`); `serving/hetero_router.py` now uses it (`serving/test_hetero_router.py`, local Ray Serve, 44 seconds).
- Two pitfalls of Ray 2.60 custom routers (both found in local testing):
  1. The default send path (strict max_ongoing not enabled) never calls `on_request_routed`, only `on_request_completed`; so bookkeeping is done at selection time and undone on retry.
  2. When `choose_replicas` returns `[]` without setting `should_backoff`, Ray retries immediately without yielding the event loop, so the completion callbacks never run and the gate deadlocks; changed to wait for a completion event (at most 50 ms).
- `serving/fake_vllm.py`: a vLLM emulator (continuous batching, chunked prefill, KV blocks, recompute preemption), used only to check the tools.
  On the emulator `capacity.py` converges (bucket 3072, --speed 4: Strict C ≈ 10.7, Relaxed ≈ 12.5 req/s); all five policies of `fleet.py` run end to end.
  **Emulator numbers are not data**; the results are not under version control (`results/emulator/`).

**Next step (cluster)**: the commands at the end of `docs/status.md`: first measure C for both GPU types (to judge S1, S2), then run card-count configuration × load fraction × 3 seeds (to judge S3).

### 2026-12-07 Independent review (Phase 2) and fixes

An agent that had not seen the derivations did an adversarial review of 10.2–10.3, D18–D20, the new code and `docs/router.md` Section 11: 9 WRONG, 7 GAP. All were handled before any $C$ data:

| # | Review finding | Action |
|---|---|---|
| W1 | When `hetero` is overloaded, requests that wait at the gate until the end are not written to the CSV, and the report judges the run as passing (reproduced: of 608 arrivals only 122 were written, judged PASS) | Register each request as soon as it arrives; `fleet_report` judges a run invalid when `n_unsent > 0`; regression test `analysis/test_capacity.py` item 5 (all 1154 written) |
| W2 | Utilization in 10.2 was written as $\lambda s$; under batching $\nu\ne1/s$ (the counterexample yields $C>\nu$) | Changed to $\rho=\lambda/\nu$, $C=\nu\,h(D/s-1)$, $r=(\nu$ ratio$)\cdot A$ |
| W3 | Ray router: a request cancelled after selection gets no completion callback, so in-flight is never decremented and the gate eventually closes permanently | Clear cancelled requests on every card selection; unit test |
| W4 | The router's bucketing uses the "nearest representative value", with boundaries 512/1152/2304, different from D20's 512/1024/2048 | `HeteroPolicy(upper=...)`; the plan carries `bucket_upper` |
| W5 | When resuming, `capacity.py` trusts an interrupted measurement (missing the slowest requests) | Require the meta to have an end time, and the number of rows = the number of requests |
| W6 | The limit in 10.2 is wrong (with Poisson arrivals the capacity as $s\to D$ is not 0); the monotonicity conjecture has a counterexample (M/D/1, speed ratio 1.2) | Rewritten; a sufficient condition is given (the elasticity of $h$ is non-increasing); our speed ratio of 3.8 is increasing in the relevant range (confirmed by re-running the reviewer's script) |
| W7 | The description of 12/03: at 24, weighted fails only in 3072; LP also makes the 5060s receive only a single class, so the two causes cannot be separated | Changed 10.2, `docs/status.md`, `docs/overview.md` |
| W8 | p95 linear interpolation hitting ∞ yields nan; a measurement with no requests crashes `validity` | Failures count as 1e9 seconds; empty measurements are judged invalid; tests |
| W9 | A late completion callback from an old, rejected attempt deducts the retry's bookkeeping | Deduct only what was recorded on the same replica; unit test |
| G10 | The tools for S3 are inconsistent with the text (weighted should use ν, judging should use D18 and D2, seeds are missing, how the four configurations are combined, the grid is too coarse) | `fleet_plan --nu`; `fleet_report --hackmd` now uses D18 and D2; S3 rewritten with a 1.1-times grid, and all four configurations must pass |
| G11 | `lp_admit` always fails under the p95 criterion; classes with λ = 0 are recorded as fully rejected | The rejecting variant now uses Q5 (goodput, token goodput, descriptive); λ = 0 does not count as rejection |
| G12 | When C = 0, the search goes all the way down to 0.0002 req/s; Relaxed gets no measurements | floor = 20 / (duration − warmup), at most 12 rates per SLO, a `converged` column |
| G13 | The false-positive rate of the stability test is above nominal (8.7% for M/M/1 at utilization 0.95) | When failing only because of instability, re-run with another seed to confirm |
| G14 | The thresholds of S1 and S2 are too loose (the model predicts 4.1 times; 1.3 times almost always passes) | S1 changed to ≥ 2.0 and S2 to ≥ 1.5 times; added S1b (it is TTFT that exceeds its target first) |
| G15 | The gate lets long requests be cut in front of indefinitely; the primary GPU type is redrawn on every retry | One first-come-first-served queue per primary GPU type; the primary GPU type is drawn only once per request |
| G16 | The formulas in Section 11 are inconsistent with the simulation code, there is no $E[X^2]$, transmission delay and clock skew are not accounted for, and R-P5.1 does not specify a statistic | Added; R-P5.1 reaches the same conclusion (fail) under two statistics and two loads |

NITs not handled: the spillover target pool has no hysteresis (it may flip back and forth near lo); `ttft_est` also counts the inputs of requests that are decoding (an overestimate, on the conservative side).

**Multi-router simulation (`analysis/multirouter_sim.py`, which uses `serving/policy.py` itself)**: R-P5.2 passes; R-P5.1's "merged estimate keeps the gate safe" fails; results in `docs/router.md` 11.1.

## 2026-12-08 Calibrated vLLM step model (twin): predict before measuring $C$ (`docs/twin.md`)

**Phase 0**: multi-router leases (the demarcation protocol / escrow kind) are deferred: they are needed only when the RTT between routers is large (WireGuard 135 ms) and there is more than one ingress replica;
Ray 2.60's experimental `CapacityQueue` is a centralized, counting version, 0.2 ms per call under hostNetwork, which is enough. Instead we do "predict before measuring $C$":
the prior work Vidur (arXiv 2405.05465) needs operator-level GPU profiling; we only have black-box client-side sweeps.

**Phase 1** (`docs/twin.md` Sections 0–3, fixed before calibration): a 5-parameter step time + the scheduling of `fake_vllm.Engine`; fixed-point linearization + NNLS calibration; the criteria T1–T4.

**Phase 2 (code)**: `fake_vllm.Engine.step_plan` now computes KV blocks incrementally (originally it recomputed every time a token was granted, O(n²));
a step-by-step comparison with the old version under random load (40 × 400 steps, > 100 preemptions) is identical; `twin.py selfcheck`: every request's TTFT and TPOT equal $\theta\cdot\Delta G+o$, and c=1 matches the hand calculation.

**Results and review** (`docs/twin.md` Sections 4–5):
- v1 (closed-loop calibration): T2 and T3 pass under the original criteria.
- Independent review: 2 WRONG, 9 GAP.
  - The most important: part of T2 was not held out, and T3 has no discriminating power and sits at the edge of the threshold.
  - It also caught a bug in `capacity.py`: "12 per SLO" was counted as the total over both SLOs, so Relaxed would stop halfway. Fixed before the cluster measurements, with a test added.
- The first revision (open-loop calibration using the measured send times) failed: saturated points are at critical load, and the iteration oscillates. Deleted.
- The second revision (closed loop + two exclusion rules, run only after they were fixed) → v2. v2 was selected by a rule fixed in advance (looking only at development data).
  - v2 T2 passes: the extrapolated TTFT is better than the saturation baseline, ×1.21 vs ×2.60.
  - **v2 T3 fails**: 5/8, 7/8; the wrong cell is the 2048 bucket of weighted@12, 0.509 vs 0.5. ±3% flips it.
- Conclusion: the twin's p95 is accurate to roughly 20%, but it cannot judge cells within 10% of the threshold.
- T4 is published with v2's predictions (all converged), with a 0.7·ν̂ control added.
- The twin predicts that the monotonicity of S1 will fail (on the 5060, B1 and B2 exceed the TPOT target first under Strict); S1b and S2 hold.

**Process lessons**:
- T3's criterion was written at the "verdict" level; most cells are far from the threshold, so anything would judge them correctly. Next time use a continuous error, or count only the cells near the threshold.
- The first version of the "exclusion rules" was written into the document without first checking which points it selected on the development data. This time it was found and fixed before fitting, with no effect on the results; in future, look first and then fix the rule.

## 2026-12-10 Item-by-item check against HackMD 12/06, filling in what was not done; predictions for 2.3 (fixed before measuring)

HackMD was last modified 2026-12-06 22:36 (+08); the content is the same as at the 12-07 alignment. This time the check was item by item against the **code** (not against `docs/status.md`), and it found 6 gaps:
2.3 scenarios A and B were both not done; 2.4 did not poll /metrics and did not scale down when preemptions increase; the reverse backfill of 2.1 did not look at live KV, and added a hysteresis that HackMD does not have;
2.1 did not take GPU types from `ray.nodes()`; the commands for the 1.3 main experiment were our own S3 (`lp` vs `weighted`, 0.3 × 1.1^k load), not HackMD's 4 comparison groups and 5 loads;
1.3 was missing the control group of Ray's built-in `PrefixCacheAffinityRouter`. All filled in (the table in `docs/status.md`); S3 is now listed as extra.

**Data (Phase 3)**: ShareGPT V3 (`anon8231489123/ShareGPT_Vicuna_unfiltered`, as listed in HackMD); the sha256 matches the Hugging Face LFS oid (`35f0e213…`).
Of 94145 conversations, 39610 have at least 2 turns within 4096 tokens; a sample of 3000 (seed 0): 4.58 turns on average, prompt p50 / p90 = 673 / 1812 tokens, answers 294 tokens on average.
Token counts use character count / 4 (the estimate in HackMD 2.1), about ±20% for English; this affects only the length distribution, not the prefix relationships.
In the multi-turn load the next turn carries the tokens vLLM actually generated, so vLLM's cache hits "previous turn's prompt + answer"; following HackMD, the router records only the prompt in `on_routed`,
so $L_{\text{cached}}$ is a lower bound (missing the previous turn's answer), and the estimate for 2.3 B is biased toward migration.

**Local checks (fake vLLM, not data)**: `serving/test_policy.py` (the KV check of the 2.1 reverse backfill, 2.3 A/B, LRU, preemption feedback),
`serving/test_hetero_router.py` (Ray Serve end to end), all 7 policies of `fleet.py` × single-turn / multi-turn run to completion with no lost requests;
after `fleet_report.py` was changed to aggregate by bucket, recomputing the 12/03 results gives shared columns identical to the committed `summary.csv`.

**Predictions for 2.3 (Phase 1, fixed before the cluster results are in)**:
- With no queueing, the condition to stay simplifies to $L_{\text{cached}}/L_{\text{in}} > 1 - \text{prefill}_{5060}/\text{prefill}_{4090} \approx 0.737$ (default prefill speeds).
  In `profiling/sharegpt_sessions.json`, turns whose length crosses a bucket boundary make up 40.2%, and of these only 20.3% have a previous-turn prompt whose share of this turn exceeds 0.737 (35.0% over all turns).
- **P23-1 (mechanism of scenario B)**: for `hetero` under multi-turn load at 50% $\Lambda_{\max}$, the number of requests whose `route` contains sticky / the number whose `route` contains sticky or migrate lies in [0.15, 0.40];
  at 120% it is higher than at 50% (queueing on the 4090 makes $\text{Cost}_{\text{migrate}}$ larger). Outside the interval, or not higher at 120% → the cost model (or the estimate of $T_{\text{queue}}$) does not hold.
- **P23-2 (effect of scenario B)**: for the turns whose `route` contains sticky or migrate, at 100% and 120% load, the median TTFT of `hetero` is not higher than 1.1 times that of `hetero_nosticky`.
  Higher → staying is worse on the real machines than estimated (for example, the 5060's cache has already been evicted). Not judged at 50% (expected to be about the same).
- **P23-3 (scenario A)**: at each load, vLLM's prefix cache hit rate (increment of `prefix_cache_hits_total` / increment of `prefix_cache_queries_total`, per replica):
  `hetero` > `hetero_noprefix`, `prefix` > `p2c`. Does not hold → the router-side LRU does not match vLLM's actual cache.
- All are single-seed, descriptive verdicts; when P23-2 is not significant, write "cannot tell apart" as-is.

### 2026-12-10 Independent review (Phase 2) and fixes

The review (given only the code and the original HackMD text, not the conclusions) found 4 WRONG, 5 GAP. All handled:
- WRONG: Ray 2.60 enables strict max_ongoing **by default** (it is off only inside Ray Client); `on_request_routed` is called when a replica accepts, and a rejected attempt also calls
  `on_request_completed` once; the original docstring had this backwards, the prefix was recorded at selection time, and rejected attempts left behind fake cache entries. Changed so that under strict only the accepting replica counts,
  and the prefix is recorded only in `on_request_routed` (the original text of HackMD 2.3); `test_hetero_router.py` passes end to end (local runs are in strict mode).
- WRONG: after migrating to the 4090, later turns still compared against the old 5060 prefix, and the migration cost assumed the 4090 recomputes everything, so they were pulled back to the 5060. Changed so that B is not done when the g pool already has an equally long cache,
  and the migration cost uses the target card's own cache (when the 4090 has no cache this is HackMD's formula). This also makes the B-type turns of P23-1/2 count only turns where the "prefix is on the slow card".
- WRONG: when a replica on a new node has no known GPU type, `primary()` raises a TypeError. Changed to re-query `ray.nodes()` (at most once every 10 seconds); replicas whose type is still unknown do not take part in routing.
- GAP: the gate did not look at `kv_cache_usage_perc` (HackMD 2.4 point 3) → added (do not accept at ≥ 75% or when the remaining KV cannot fit the request; an empty card still accepts).
- GAP: the multi-turn load is closed-loop, so the actual rate is below nominal and depends on how fast the policy is → a 60-second warm-up first, and `rate_real` added to the report; LOADS are nominal values for multi-turn conversations (P23 verdicts use the nominal load; the report includes the actual rate).
- GAP: at the same rate all policies share the seed and have the same prompts, so the cache from one run may be hit by the next → prompt contents are salted by the output file name (arrivals and think times stay the same).
- Recorded as-is, not changed: default budget = 75% of KV (HackMD wants the sweet spot, waiting for 1.1); the Ray version cannot get /metrics (`LLMServer.record_routing_stats` does not report it);
  migrate and other counts in `hetero_stats` include gate retries (see the per-request `route` column).

## 2026-12-14 HAMi slicing P6 / P7: details fixed before measuring

The team chose to measure P6 and P7 (`docs/model.md` Section 9 item 3) on one 4090 (the only GPU type that can be scheduled now; the 5060 nodes are cordoned).
The predictions and pass conditions are unchanged (`docs/model_v2_nu.md` 7.3, `analysis/estimate.py` D7, D11–D13). Details that 7.3 left open, fixed here before any P6 / P7 data:
- **Setup**: vLLM v0.29.0-cu129, Qwen2.5-1.5B-Instruct, `--gpu-memory-utilization 0.85`, `--max-model-len 4096` (the defaults of `render_smoke.sh` / `render_slices.sh`, same as P5); K = 3; all runs on the same 4090 node.
- **Offered load for the saturated completion rate** (Section 4: 2 × the estimated capacity, 300 s, window 60–240 s). Estimated capacity = the sweep ν̂ of the whole 4090 (11-25: (128, 1024) 17.87, (3072, 64) 11.69 req/s),
  and one third of it per slice: whole 4090 36 / 24 req/s, each slice 12 / 8 req/s. A run counts only if valid (D12) and its backlog keeps growing (otherwise it was not saturated; rerun at a higher rate).
- **P6**: the three slices each get their own load pod, started together; the `t0_epoch` of the three must be within 10 s of each other, otherwise rerun.
  The slices' completion rates are each measured in their own 60–240 s window and summed.
- **P7**: victim = slice 1, `sweep.py --in-lens 128 --out-lens 512 --concurrency 1` (default rounds / requests per point). "Neighbours idle" = slices 2 and 3 deployed but sent nothing;
  "neighbours fully loaded" = slices 2 and 3 each get (128, 1024) at 12 req/s for 600 s, the victim's sweep starts 60 s after they start and must finish before they stop sending.
- **Capped mode**: P6 in capped mode is descriptive (7.3 predicts only free mode).
- Single run per condition (no seeds); before and after each run, check that no pod from outside `heteroserve` is on that node.

### 2026-12-14 Results: P6 passes, P7 fails (`gpucores` has no effect)

All runs on one 4090 node (07:28–09:54 UTC), driver `run_hami.sh` (now `scripts/hami_p6_p7.sh`, which also passes `--start-at`) in a separate clone on the cluster host; results in `results/profiling/20261214t*` (no cluster info per `check_no_cluster_info.sh`).
Every open-loop run is valid (D12); the only failures are client timeouts of the overloaded slices. Every saturated-rate run has a growing backlog.

**P6 (free, K = 3)** — passes (`estimate.p6`: `passed=True`, `a4_violated=False`):

| class | whole 4090 | sum of 3 slices | ratio | prediction |
|---|---|---|---|---|
| (128, 1024) | 13.62 req/s | 10.59 (3.55 + 3.51 + 3.53) | 0.778 | ≤ 0.8 |
| (3072, 64) | 11.66 req/s | 10.83 (3.60 + 3.61 + 3.62) | 0.929 | ≥ 0.878 |

t0 spread 6.2 s / 3.2 s. The decode side is close to its threshold: counting all three slices in their common window instead of each in its own (descriptive, not the pre-registered method) gives 0.798. Single run.
The whole-4090 open-loop saturated rate for (128, 1024) (13.62) is below the sweep ν̂ (17.87); for (3072, 64) it matches (11.66 vs 11.69).

**P7** — fails (`estimate.p7`: `passed=False`):

| victim TPOT p50 | neighbours idle | neighbours loaded | ratio | prediction |
|---|---|---|---|---|
| free | 4.20 ms | 16.98 ms | 4.04 | ≥ 1.5 ✓ |
| capped (`gpucores=33`) | 4.20 ms | 16.92 ms | 4.03 | ≤ 1.2 ✗ |
| capped idle slower than free? | 4.2024 vs 4.2036 ms | | | strictly slower ✗ |

The victim's sweep ran inside the neighbours' sending window (free: t0+101–386 s; capped: t0+81–356 s). In the capped pods HAMi did apply the limit (`CUDA_DEVICE_SM_LIMIT=33`, `libvgpu.so` preloaded),
but neither latency nor throughput changed: capped P6 (descriptive) = 0.781 decode, 0.930 prefill, the same as free.
Untested explanations: vLLM decodes through CUDA graphs, which may bypass HAMi-core's per-kernel-launch throttling; or the NVML-feedback limiter never engages for this workload. A next (exploratory) check would be capped with `--enforce-eager`.

**Conclusion for Section 7 of `docs/model.md`**: on this cluster HAMi slicing isolates memory capacity only. Throughput loss is ~22% for decode-heavy and ~7% for prefill-heavy load, and a fully loaded neighbour makes a slice's TPOT about 4× worse in both compute modes.

**Deviations / incidents**: capped P6 decode try 1 lost slice 2 (its load generator got no `/v1/models` answer within 10 s, right after the P7 neighbour load ended); the capped P6 retries started 18–46 s apart,
because `pip install aiohttp` in the load pods took 11–47 s (network), so capped P6 does not meet the 10 s rule and is descriptive only (its common-window ratios agree within 0.02).
To start load pods together in future, have loadgen wait for an agreed wall-clock start instead of relying on pod start-up time.

## 2026-12-14 Exploratory: does `gpucores` work without CUDA graphs? (fixed before measuring)

P7 found that `gpucores=33` changes nothing (capped = free, idle and loaded). Candidate explanation: vLLM decodes through CUDA graphs, and a graph launch
may bypass HAMi-core's throttling of individual kernel launches. Check: repeat P7 in both modes with `vllm serve --enforce-eager` (no CUDA graphs),
everything else as on 12-14 (same 4090 node if free, K = 3, victim (128, 512) c=1 via `sweep.py`, neighbours (128, 1024) at 12 req/s for 600 s with `--timeout 120`, victim starts after 60 s of load).
Eager mode is slower by itself, so the comparison is eager-capped vs eager-free, not vs the 12-14 numbers. **Exploratory, one run per condition; it does not change the P7 verdict.**
- **E1 (throttling engages without graphs)**: eager-capped idle TPOT p50 ≥ 1.10 × eager-free idle, **or** eager-capped loaded/idle ratio ≤ 0.8 × the eager-free ratio.
- If E1 holds: graphs are the likely reason `gpucores` had no effect on 12-14. If not: graphs are not the (only) reason; the next suspect is the NVML-feedback limiter.
- Also reported: eager-free idle and loaded TPOT vs the 12-14 graph-mode numbers (4.20 / 16.98 ms), descriptive.

### 2026-12-14 Results: E1 does not hold (CUDA graphs are not why `gpucores` has no effect)

Run 10:51–11:33 UTC on the same 4090 node, `scripts/render_slices.sh` output plus `--enforce-eager`, 3 slices (`results/profiling/20261214t1*eager*`, status `eager_status_20261214.txt`).
All four victim runs: 32 requests, 0 failed; victim windows at neighbour t0 + 96–384 s (free) and + 85–373 s (capped), inside the load. Neighbour runs pass D12.

| mode (eager) | victim TPOT p50 idle | loaded | loaded / idle | neighbour completion rate (req/s) |
|---|---|---|---|---|
| free (`gpucores: 0`) | 5.45 ms | 17.69 ms | 3.25 | 3.24, 3.23 |
| capped (`gpucores: 33`) | 5.76 ms | 17.66 ms | 3.07 | 3.18, 3.19 |

- **E1**: capped idle / free idle = 1.056 (< 1.10) and capped ratio / free ratio = 0.945 (> 0.8) → **does not hold**. Without CUDA graphs `gpucores=33` still has almost no effect on latency or throughput (at most ~6% slower idle, ~2% lower neighbour throughput, within what one run can resolve).
- Eager vs graph mode (descriptive): idle 5.45 vs 4.20 ms (graphs save ~23%); loaded about the same (17.69 vs 16.98 ms), so contention, not launch overhead, dominates the loaded case.
- For reference, the 12-14 graph-mode neighbour rates were free 3.04 / 3.20, capped 2.96 / 2.71 req/s.
- Next suspect (not tested): HAMi-core's limiter itself, which throttles from utilization feedback and may not hold back a process when the card is shared with only other capped processes. Checking it needs HAMi-core logs (`LIBCUDA_LOG_LEVEL`) or a pure-CUDA microbenchmark, outside this project's scope.

## 2026-12-14 Stage 1.1: SLO capacity C on both GPU types

Commands as in `docs/status.md` (whole-card `vllm-smoke-5060` / `-4090`, load pod on the same node, Azure conv trace, 300 s per rate, Strict 0.5 s / 50 ms, Relaxed 1.5 s / 100 ms).
Two tool bugs stopped the first attempts before any valid data and were fixed first (no measurement was discarded for its result):
1. The trace ConfigMap (0.7 MB) exceeded the 256 KiB last-applied annotation of client-side `kubectl apply` → server-side apply (`ad9e263`).
2. `/v1/models` was asked once with a 10 s timeout; after an overloaded run vLLM answered too late and the 5060 search ended with a `KeyError` after 5 runs → retry for up to 3 min (`e4a97d7`). The 5060 search was restarted from scratch; the 4090 search ran through unaffected.

Results (`results/profiling/20261214t121421z-capacity-rtx5060`, `20261214t114619z-capacity-rtx4090`; 39 + 29 runs, 0 invalid, all cells converged, none censored or non-monotone):

| Bucket | 5060 Strict | 5060 Relaxed | 4090 Strict | 4090 Relaxed | r Strict | r Relaxed |
|---|---|---|---|---|---|---|
| B1 (256) | 20.6 | 21.7 | 84.2 | 84.2 | 4.08 | 3.88 |
| B2 (768) | 7.27 | 7.65 | 26.1 | 26.1 | 3.59 | 3.41 |
| B3 (1536) | 3.56 | 3.94 | 14.5 | 14.5 | 4.08 | 3.69 |
| B4 (3072) | 0.619 | 2.31 | 9.84 | 10.9 | 15.9 | 4.71 |

Verdicts against criteria fixed before the data:
- **T4 (twin.md 3)**: twin 12/16 cells within 1.3× (= 0.75, threshold ≥ 0.75), control 0.7 ν̂ 10/16 → **passes**, at the threshold. Misses: 4090 B1 both SLOs, 4090 B2 Relaxed (twin +29–39%), 5060 B4 Strict (−47%).
- **S1 (model.md 10.3)**: r_B4 / r_B1 = 3.9 ≥ 2.0, but B1→B2 drops 12% (> 5%) → **fails**; the twin predicted this failure (it predicted −9.8%).
- **S1b**: 5060 at the first failing Strict rate fails on TTFT in B3 (0.540 s, TPOT 45.8 ms) and B4 (0.509 s, 17.0 ms) → **holds**.
- **S2**: 3.9 ≥ 1.5 × 1.21 → **holds** (Strict / Relaxed = 3.2; model ≈ 3.3, twin 4.8).
- Reading: the comparative advantage of the 4090 is flat (≈ 3.6–4.1×) for B1–B3 and jumps only at B4 under Strict, where the 5060's unloaded TTFT is close to the 0.5 s deadline. For planning this means "B4 goes to the 4090" matters much more than any ordering among B1–B3.
- Files: the per-request CSVs (`b<bucket>_r<rate>.csv`) are committed gzipped (`.csv.gz`, 56 MB → about 12 MB); `gunzip` them before re-running `estimate.py` on single runs. `capacity.json` holds every run's p95, CI, backlog test and verdict.

## 2026-12-14 Stage 1.2 plans and stage 1.3 setup (fixed before measuring)

1.2: `fleet_plan.py --capacity <the two 1.1 capacity.json> --slo strict` for the four HackMD configurations (`results/fleet/plan_strict_*.json`).
LP capacity Λ_max (req/s) and the baselines' bounds: 12/1 77.7 (rr 36.2, p2c 39.5), 12/3 126.5 (41.7, 53.1), 6/3 95.2 (25.0, 40.1), 4/1 42.2 (13.9, 18.6).
The plan is the same in shape for all four: B1 and B4 to the 4090, B2 to the 5060s, B3 split (4/1: 80% to the 5060s). Comparative-advantage order 3072 > 256 > 1536 > 768, not monotone in length (S1).

1.3: only 10 5060 nodes are usable today (two are NotReady), so 12/1 and 12/3 cannot run. Order: **4/1 first** (4 × 5060 + 1 × 4090 + a load node), then 6/3 if three 4090s are free.
Everything else as in `docs/status.md`: 11 policies (rr, p2c, prefix, lp, lp_rr, lp_p2c, lp_prefix, lp_admit, lp_admit_rr, lp_admit_p2c, lp_admit_prefix) × loads 0.5, 0.8, 1, 1.2, 1.5 × Λ_max,
one seed, 180 s per run + 60 s grace; reported with `fleet_report.py --hackmd 0.5,0.05` (Strict) and `1.5,0.1` (Relaxed). Descriptive comparison (HackMD 1.3 has no pass criterion); S3 (lp vs weighted, 3 seeds) is a separate experiment.

### 2026-12-14 Stage 1.3 results, configuration 4/1

Run 15:50–19:14 UTC (`results/fleet/20261214t154953z-fleet`), 4 × 5060 + 1 × 4090 whole cards, load pod on a fifth 5060 node, rates 21.1 / 33.7 / 42.2 / 50.6 / 63.3 req/s (0.5–1.5 × Λ_max = 42.18).
All runs: lag p99 ≤ 4 ms; requests cancelled only above Λ_max.

**lp_admit bug found and rerun**: below Λ_max the first run's lp_admit* sent 100% (0.5×) and 75% (0.8×) of requests to the 4090 and failed. Cause: the admission LP (max accepted) has many optimal splits below capacity, and HiGHS returned a vertex that fills the 4090 exactly to C while the 5060s idle.
Fixed in `upper_bound.solve_admission` (second LP: least max-utilization among the optimal splits; `c124c86`), then all lp_admit* × 5 loads were rerun 19:20–20:34 (`results/fleet/20261214t192001z-fleet`). The first lp_admit* runs are kept under `invalid_degenerate_admission/`, not used.

Goodput rate (highest load at which every bucket passes; `fleet_report.py`), req/s:

| policy | Strict | Relaxed |
|---|---|---|
| rr, prefix | 21.1 (0.5×) | 21.1 |
| p2c | 21.1 | 33.7 (0.8×) |
| lp, lp_admit (random within a type) | 33.7 (0.8×) | 42.2 |
| lp_rr, lp_p2c, lp_prefix, lp_admit_rr, lp_admit_p2c, lp_admit_prefix | **42.2 (1.0×)** | 42.2 |

- The LP split doubles the Strict goodput of every class-unaware baseline (42.2 vs 21.1). The plan's own bounds for rr (13.9) and p2c (18.6) were conservative: both passed at 21.1.
- Within a GPU type, random choice is the weak point: lp and lp_admit fail at exactly Λ_max (worst bucket attainment 0.92), while rr / p2c / prefix inside the type pass (≥ 0.97).
- rr and prefix send 20% of requests to the 4090 (its share of the 5 cards); p2c 31–39%; the LP variants 60%. rr and prefix collapse at 0.8× (TTFT p50 4.5–5 s), p2c degrades more slowly.
- Above Λ_max no policy meets the SLO in every bucket. Admission (rejects 7% at 1.2×, 16% at 1.5×, all from B4 first) keeps 27–34 SLO-meeting req/s at 1.2× and 17–26 at 1.5×; without admission lp* falls to 10–17 and < 1. Rejecting until each type sits exactly at C leaves no margin, so admission alone does not restore SLO compliance.
- Files: per-request CSVs gzipped; `report_strict.txt` / `report_relaxed.txt` and `summary_*.csv` in each run directory.

## 2026-12-14 Stage 2a setup (fixed before measuring)

Single-turn Azure load on the same 4/1 fleet and plan as 1.3 (the third 4090 is still in use by someone else, so 6/3 waits).
Policies lp_p2c (control, the best 1.3 baseline), hetero, hetero_nospill, hetero_nogate; loads 0.5, 0.8, 1, 1.2, 1.5 × Λ_max; `HETERO_ARGS="--deadline 0.5"` (Strict TTFT), other hetero parameters at `DEFAULT_PROFILE`.
HackMD gives no experiment design or criterion for stage 2, so this is descriptive: goodput rate and SLO-meeting rate per policy, and what spill / gate change relative to hetero.

### 2026-12-14 Stage 2a results (single-turn Azure, 4/1)

Run 20:40–21:56 UTC (`results/fleet/20261214t204030z-fleet`), 20 runs, no client lag except hetero / hetero_nospill at 1.5× (lag p99 60 ms, from gating).

| policy | goodput Strict | Relaxed | worst-bucket attainment at 1.0× | SLO-meeting req/s at 1.2× |
|---|---|---|---|---|
| lp_p2c (control) | **42.2** | 42.2 | 0.978 | 17.1 |
| hetero_nospill | **42.2** | 42.2 | 0.963 | 4.6 |
| hetero | 33.7 | 33.7 | 0.788 | 6.0 |
| hetero_nogate | 33.7 | 33.7 | 0.742 | 10.8 |

- Below Λ_max the stage-2 router behaves like the LP split (60% to the 4090) and passes; it does not add goodput over lp_p2c on this single-turn load.
- Spill is almost never used at ≤ 1.0× (4 and 1 spilled requests at 0.8× and 1.0×). hetero and hetero_nospill differ by **one** spilled request at 1.0×, yet their worst-bucket attainment is 0.79 vs 0.96:
  at exactly Λ_max a single seed cannot separate these policies (the run-to-run spread is larger than the policy effect). The 1.0× verdicts are therefore "cannot tell apart", not "spill hurts".
- At 1.2× spill sends 454 requests (5%) to the 5060s, mostly B1, and the gate holds requests at the router (median wait 7.4 s), so nothing is cancelled (ok 100%) but TTFT rises to a median of 9.8 s; SLO-meeting rate 6.0 req/s.
  Without the gate (hetero_nogate) requests are cancelled instead and the SLO-meeting rate is 10.8; lp_p2c keeps 17.1. In overload, holding requests at the router does not help the SLO; admission (1.3: 27–34 req/s at 1.2×) does.

### 2026-12-15 Stage 2b results (ShareGPT multi-turn, 4/1) and the 2.3 predictions

Run 2026-12-14 21:59 – 12-15 00:48 UTC (`results/fleet/20261214t215858z-fleet`), sessions plan `plan_strict_sessions_4x5060_1x4090.json` (Λ_max = 51.8), THINK = 5 s, nominal loads 25.9 / 41.4 / 51.8 / 62.1 / 77.7 req/s.
The load is closed-loop, so the real rate (`rate_real`) falls below nominal when a policy slows down: at 1.5× it is 49–50 req/s for the hetero variants and 68–71 for lp_p2c / lp_prefix / p2c / prefix. Overload comparisons are therefore not at equal offered load.

Goodput rate (Strict and Relaxed alike): hetero, hetero_noprefix, hetero_nosticky, lp_p2c, lp_prefix **41.4 (0.8×)**; p2c and prefix 25.9 (0.5×). At 1.0× no policy passes every bucket;
SLO-meeting rate at 1.0×: hetero_nosticky 38.9, hetero 37.4, lp_prefix 32.2, hetero_noprefix 31.7, p2c 23.7, lp_p2c 23.1, prefix 10.8.

Pre-registered (2026-12-10) verdicts, single seed:
- **P23-1 fails**: sticky / (sticky + migrate) for hetero is 0.038 at 0.5× (interval [0.15, 0.40]); it does rise at 1.2× (0.41). Below capacity the router almost always migrates the prefix to the 4090, so the cost model's stay condition (cached share > 0.737) is rarely met, as the 12-10 estimate (20% of crossing turns) suggested it might be, but even less often.
- **P23-2 fails, by a hair at 1.0×**: median TTFT of the B turns, hetero / hetero_nosticky = 0.0928 / 0.0842 s = **1.102** at 1.0× (criterion ≤ 1.10) and 2.54 / 7.63 = 0.33 at 1.2×. Staying clearly helps once the 4090 queues (1.2×); at 1.0× the two cannot be told apart with one seed.
- **P23-3 holds**: vLLM prefix-cache hit rate hetero > hetero_noprefix at every load (0.55 vs 0.42, 0.53 vs 0.40, 0.36 vs 0.30, 0.28 vs 0.18, 0.17 vs 0.10) and prefix > p2c at every load (0.85 vs 0.32, 0.41 vs 0.27, 0.23 vs 0.21, 0.23 vs 0.19, 0.25 vs 0.17). The router-side LRU tracks the real cache.

## 2026-12-15 S3 on configuration 4/1 (setup fixed before measuring)

S3 exactly as written in `docs/model.md` 10.3 (lp vs weighted, loads 0.3 × 1.1^k × Λ_max for k = 0..15, 3 seeds, 180 s each, D18 per bucket, goodput = D2), on 4/1 only, the one configuration the cluster allows today
(`plan_strict_nu_4x5060_1x4090.json`: the same LP split as 1.3, plus ν type weights 7.28 / 26.55 for weighted). S3's pass criterion needs all four configurations, so this run can only give the 4/1 part: goodput(lp) / goodput(weighted) here, not the verdict.

### 2026-12-15 S3 results on 4/1

Run 01:27–07:01 UTC (`results/fleet/20261215t012728z-fleet`), 96 runs (16 loads × 2 policies × 3 seeds), no cancelled requests below Λ_max. A rate passes when all 3 seeds pass D18 in every bucket; goodput = D2 (the grid point before the first failing one).

| | grid 12.7 → 52.9 req/s (0.3–1.25 × 42.18) | goodput |
|---|---|---|
| Strict, lp | `PPPPPPPPPPPP....` | **36.1** (0.86×) |
| Strict, weighted | `PPPPP..P........` | **18.5** (0.44×) |
| Relaxed, lp | `PPPPPPPPPPPPP...` | 39.7 |
| Relaxed, weighted | `PPPPPPPPPPPPP...` | 39.7 |

- Strict: goodput(lp) / goodput(weighted) = **1.95 ≥ 1.2**, so 4/1 meets S3's criterion. The S3 verdict itself needs the other three configurations (12/1, 3/12, 3/6), which the cluster cannot run today; S3 stays **undecided** (1 of 4 configurations, passing).
- Relaxed: the two tie (39.7 = 39.7), as in the 12/03 data. The gap appears only under the strict deadline, which is the mechanism of `docs/model.md` 10.2 (the slow GPU's unloaded latency approaches the deadline).
- weighted passes again at 24.7 after failing at 20.4 and 22.4; D2 counts the first failure, as fixed before the data.
## 2026-12-15 HackMD 1.1: SLO capacity $C$ on the cluster; 1.2: LP plans from $C$

**1.1 run.** One vLLM pod per GPU type (5060 and 4090 smoke pods, Qwen2.5-1.5B, vLLM 0.29.0), load pod on the same node, both GPU types measured in parallel, 10:00–13:24 UTC.
Commands exactly as in `docs/status.md` (`MODE=capacity`, Azure conv trace, the published `--start`). Results: `results/profiling/20261215t100045z-capacity-rtx5060`, `20261215t100130z-capacity-rtx4090` (`capacity.json` + every run's CSV; no cluster info per `check_no_cluster_info.sh`).
Incident: the first launch failed because the 700 KB trace ConfigMap exceeded the 256 KB `last-applied` annotation limit of client-side `kubectl apply`; `scripts/profile_incluster.sh` now uses server-side apply. Nothing was measured in the failed launch.

All 16 cells converged (bracket ≤ 5%), none censored, none non-monotone. $C$ in req/s (twin prediction from `docs/twin.md` Section 5 in parentheses):

| Bucket | 5060 Strict | 5060 Relaxed | 4090 Strict | 4090 Relaxed | $r$ Strict | $r$ Relaxed |
|---|---|---|---|---|---|---|
| B1 (256) | 20.6 (23.4) | 21.7 (26.6) | 84.2 (114.1) | 84.2 (117.0) | 4.08 | 3.88 |
| B2 (768) | 7.27 (7.65) | 7.65 (8.04) | 26.1 (33.6) | 26.1 (34.5) | 3.59 | 3.41 |
| B3 (1536) | 3.56 (2.83) | 4.04 (3.84) | 14.5 (16.5) | 14.5 (17.4) | 4.08 | 3.60 |
| B4 (3072) | 0.619 (0.328) | 2.31 (2.04) | 9.84 (10.35) | 10.9 (12.05) | 15.9 | 4.71 |

- On the 4090, Strict = Relaxed for B1–B3: beyond $C$ the backlog grows (TTFT tens to hundreds of seconds, `stable=False`), i.e. the 4090 hits a throughput cliff before either latency threshold. The twin does not reproduce this cliff and overestimates the 4090 at short lengths by 30–40%.
- On the 5060, B1 and B2 first fail on **TPOT** (B1: 58.8 ms at 21.1 req/s; B2: 52.4 ms at 7.45 req/s), B3 and B4 on **TTFT** (B3: 0.535 s at 3.65; B4: 0.502 s at 0.634), as the twin predicted.

**Pre-registered verdicts** (criteria from `docs/model.md` 10.3 and `docs/twin.md` T4, unchanged):
- **T4 passes, at the threshold**: twin within ×1.3 in 12/16 cells (75% ≥ 75%), control $0.7\hat\nu$ 10/16 (strictly less ✓). Misses: 5060 B4 Strict (twin ×0.53, the cell flagged in advance as most unstable), 4090 B1 both SLOs (×1.36, ×1.39), 4090 B2 Relaxed (×1.32).
- **S1 fails**: $r_{B4}/r_{B1}$ = 3.90 ≥ 2.0 ✓, but B1→B2 drops 12% (> 5%) ✗ — the failure the twin predicted (it predicted −9.8%).
- **S1b holds**: 5060 B3 and B4 fail first on TTFT.
- **S2 holds**: $(r_{B4}/r_{B1})_\text{Strict}$ = 3.90 ≥ 1.5 × 1.215 (Relaxed); the ratio of the two is 3.2 (model predicted about 3.3).

So comparative advantage is not monotone in length: B4 stands far apart under Strict (15.9), while B1–B3 are 3.6–4.1 with B2 the lowest. The LP's optimal cut is therefore not a single length threshold.

**1.2 plans.** `fleet_plan.py --capacity <both> --nu results/profiling/20261125t120618z-sweep-rtx4090/nu_merged_both_gpus.txt --slo {strict,relaxed} --n ...` (`--nu` only sets the `weighted` speed ratio, as required by S3), files `results/fleet/plan_{strict,relaxed}_{a}x5060_{b}x4090.json`.
Order of comparative advantage (both SLOs): 3072 > 256 > 1536 > 768 (`monotone: false`; under Strict 256 and 1536 tie at 4.083 vs 4.082, so the order between them is not meaningful).

| Config (5060 : 4090) | 4090 share Strict (256 / 768 / 1536 / 3072) | $\Lambda$ Strict: LP / pool / P2C / RR | 4090 share Relaxed | $\Lambda$ Relaxed: LP / pool / P2C / RR |
|---|---|---|---|---|
| 12 : 1 | 0 / 0 / 0 / 0.91 | 77.7 / 54.5 / 39.5 / 36.2 | 0 / 0 / 0 / 0.84 | 92.5 / 88.1 / 78.5 / 72.0 |
| 12 : 3 | 1 / 0 / 0.20 / 1 | 126.5 / 96.6 / 53.1 / 41.7 | 1 / 0 / 0.17 / 1 | 138.1 / 131.5 / 105.7 / 83.0 |
| 6 : 3 | 1 / 0 / 0.52 / 1 | 95.2 / 79.9 / 40.1 / 25.0 | 1 / 0 / 0.49 / 1 | 101.8 / 98.3 / 79.7 / 49.8 |
| 4 : 1 | 1 / 0 / 0.20 / 1 | 42.2 / 32.2 / 18.6 / 13.9 | 1 / 0 / 0.17 / 1 | 46.0 / 43.8 / 36.9 / 27.7 |

These are model upper bounds (additivity of $C$ assumed, Q1/Q2 untested). Under Strict the LP bound is 1.2–1.4× the pooled bound and 2–3.8× RR; under Relaxed the LP gains over pooling only 3.5–5%.
That predicts S3 (lp vs weighted, ≥ 1.2×) is plausible under Strict and that Relaxed will show little difference. Next: 1.3 needs 13–15 nodes (one 5060 is NotReady).

### 2026-12-15 Note: two independent 1.1 runs agree

Stage 1.1 was measured twice, independently: 2026-12-14 (`results/profiling/20261214t121421z-capacity-rtx5060`, `20261214t114619z-capacity-rtx4090`; used for every 1.3 / 2a / 2b / S3 run above) and 2026-12-15 (`20261215t100045z-capacity-rtx5060`, `20261215t100130z-capacity-rtx4090`). 15 of 16 cells give the same $C$; the one difference is 5060 B3 Relaxed, 3.94 vs 4.04 (one step of the 5% grid). All verdicts (T4, S1, S1b, S2) are the same. The `plan_strict_*` files at `results/fleet/` are the 12-15 ones (same split `x`; their `type_weight` is ν, used only by `weighted`); each fleet run directory keeps the exact `plan.json` it used.

## 2026-12-16 Stage 1.3 and S3 on configuration 6/3 (setup fixed before measuring)

A third free 4090 is available, so 6/3 runs now: 6 × 5060 + 3 × 4090 whole cards, load pod on a seventh 5060 node. Plan `results/fleet/plan_strict_6x5060_3x4090.json` (Λ_max = 95.2; B1 and B4 to the 4090s, B2 to the 5060s, B3 52% to the 4090s; ν type weights for `weighted`).
- 1.3: exactly as on 4/1 (11 policies × loads 0.5, 0.8, 1, 1.2, 1.5 × Λ_max, one seed, `fleet_report.py` Strict and Relaxed).
- Then S3: exactly as on 4/1 (lp vs weighted, 0.3 × 1.1^k × Λ_max for k = 0..15, 3 seeds, D18 per bucket, D2). With 4/1 this makes 2 of the 4 configurations; the S3 verdict still needs 12/1 and 12/3.
- **Aborted before any measurement (2026-12-15 18:47 UTC)**: the third 4090 node reported Ready with a free GPU, but kubelet could not create pod directories on it (`mkdir /var/lib/kubelet/pods/...: input/output error`, 140 retries in 34 min), so no pod can start there. The run was stopped during the image pre-pull; no vLLM was deployed and nothing was measured. 6/3 waits for a working third 4090.
- **Restarted 2026-12-16**, queued right after the 2a 3-seed run below, with a different third 4090 (same driver 550 as the other 4090s). It was checked first with the real image: like every node with toolkit 1.17.5, it adds `00-compat-*.conf` to containers (Error 804 on GeForce, `research/env_check.md`), and with the template's existing removal of that file a bf16 matmul runs. Setup and criteria unchanged.
- **Second attempt aborted (2026-12-15 22:15 UTC, after 4 of 55 runs)**: all 9 vLLM pods became Ready and rr, p2c, prefix and lp at 0.5× completed (`results/fleet/20261215t215312z-fleet` on the cluster, not committed: incomplete).
  170 s into the lp run the vLLM on the third 4090 stopped serving (99 failed requests, all on that backend: connection refused, and one response cut off mid-stream); the other 8 backends were normal throughout, at 0.5× load. Its `/v1/models` then gave no answer for 180 s and `fleet_compare.sh` stopped.
  Cause unknown: the node stayed Ready with no other pods on it, and the vLLM pod (with its log) was deleted at cleanup. `fleet_compare.sh` now saves each vLLM pod's status and log tail before deleting the pods when a run fails.
  **Cause (checked on the node by the user, 2026-12-16)**: the GPU is fine (`nvidia-smi` normal, no Xid or OOM in the kernel log). The node's unattended-upgrade started at 22:09:59 UTC, upgraded dpkg at 22:10:19 and reloaded systemd at 22:10:20; container shims disconnected at 22:11:09 and 22:11:30. Presumed: after the daemon reload, running containers lost access to the GPU devices and vLLM crashed.
  In our data (load-generator node's clock) the vLLM answered its last request at 22:11:17.0 and refused connections from 22:11:17.4, so it stopped about 8 s after the first shim disconnect; the two nodes' clocks were not compared.
  The node's automatic updates run between 06:00 and 07:00 (+08), so fleet runs on it must not span that window.
- **Third attempt started 2026-12-16 04:08 UTC** (12:08 +08, expected to end around 13:30 UTC, well before the update window), same setup.

## 2026-12-16 Stage 2a with 3 seeds near Λ_max (setup fixed before measuring)

Why: in 2a (one seed) hetero and hetero_nospill differed by one spilled request at 1.0× yet had worst-bucket attainment 0.79 vs 0.96, so one seed cannot tell whether spill or the gate costs SLO at capacity.
6/3 still waits for a third working 4090, so this runs on 4/1 again.

Setup: same fleet, plan and parameters as 2a (`plan_strict_4x5060_1x4090.json`, Λ_max = 42.18; 4 × 5060 + 1 × 4090 whole cards, load pod on a fifth 5060 node; `HETERO_ARGS="--deadline 0.5"`, 180 s + 60 s grace),
policies lp_p2c, hetero, hetero_nospill, hetero_nogate, loads **0.9, 1.0, 1.1 × Λ_max** (37.96 / 42.18 / 46.40 req/s), **SEEDS = 3** (`fleet_compare.sh` seeds 100·i + s, seed loop outermost, so the three seeds are spread over the run). 36 runs, about 2.5 h.
Reported with `fleet_report.py --hackmd 0.5,0.05` (Strict) and `1.5,0.1` (Relaxed).

Criteria (fixed now):
- **R1 (spill)**: at each load, compare the Strict worst-bucket attainment of the three hetero seeds with the three hetero_nospill seeds. "Spill hurts" if all three hetero values are below all three hetero_nospill values, "spill helps" if all are above, otherwise "cannot be told apart with 3 seeds". (Complete separation of 3 vs 3 has probability 1/20 per direction when the two policies are the same.)
- **R2 (gate)**: the same rule for hetero vs hetero_nogate.
- **R3 (pass)**: a policy passes a load when all three seeds pass every bucket (the S3 rule); reported per policy and load, Strict and Relaxed.
- Descriptive: the spread (min–max over seeds) of worst-bucket attainment per policy and load, compared with the 2a single-seed gaps; spilled and gated requests per run.

### 2026-12-16 Stage 2a with 3 seeds: results

Run 19:43–21:52 UTC (`results/fleet/20261215t193954z-fleet`), 36 runs (4 policies × 3 loads × 3 seeds; the policy order is shuffled per seed, and within a seed all policies get the same arrival sequence). No cancelled requests.
Worst-bucket attainment under Strict, seeds s0 / s1 / s2 (`report_strict.txt`; at 1.0× the seeds are 100, 101, 102):

| policy | 0.9× (37.96) | 1.0× (42.18) | 1.1× (46.39) |
|---|---|---|---|
| lp_p2c | 0.980 / 0.982 / 0.980 | **0.175** / 0.974 / 0.983 | 0.123 / 0.159 / 0.219 |
| hetero | 0.982 / 0.987 / 0.992 | **0.275** / 0.979 / 0.979 | 0.107 / 0.046 / 0.229 |
| hetero_nospill | 0.991 / 0.988 / 0.991 | **0.182** / 0.975 / 0.979 | 0.118 / 0.090 / 0.232 |
| hetero_nogate | 0.984 / 0.993 / 0.984 | **0.184** / 0.413 / 0.971 | 0.093 / 0.048 / 0.232 |

Pre-registered verdicts:
- **R1 (spill): cannot be told apart with 3 seeds** at 0.9×, 1.0× and 1.1× (the hetero and hetero_nospill values overlap at every load). Spill is almost unused at ≤ 1.0× (0–12 spilled requests per run); at 1.1× hetero spills 228–546.
- **R2 (gate): cannot be told apart with 3 seeds** at all three loads.
- **R3 (pass)**: every policy passes 0.9× (all seeds, Strict and Relaxed); no policy passes 1.0× or 1.1×. At 1.0× seed s0 fails for **all four** policies (Strict and Relaxed), and hetero_nogate also fails s1.
  So with 3 seeds the Strict goodput of all four policies is 37.96 (0.9×). The 42.2 (1.0×) of lp_p2c and hetero_nospill in the one-seed 2a run, and of the LP variants in the one-seed 1.3 run, is not robust across arrival sequences.

Exploratory (not pre-registered): is the s0 failure at 1.0× caused by the arrival sequence or by the cluster at that time?
The four s0 runs started 3.5 min apart (20:24–20:35) but share the arrival sequence. Per 20-s window of scheduled send time, TTFT p95 leaves 0.3–0.5 s at the **same point in all four runs** (40–60 s into the run, after windows with 150 and 140 B4 arrivals against about 120 on average) and then keeps growing to 11–18 s: the backlog never drains at 1.0×.
With s1 the same windows stay at 0.3–0.4 s for lp_p2c, hetero and hetero_nospill. So the failure follows the arrival sequence, not the time. Interpretation (not tested): at exactly Λ_max there is no headroom, so a burst of long prompts starts a backlog that cannot drain. The gate (hetero) delays it (TTFT p95 0.88 s at 60 s vs 6.25 s for lp_p2c) but does not prevent it.
This also explains the one-seed 2a gap at 1.0× (hetero 0.79 vs hetero_nospill 0.96): here the spread within one policy at 1.0× is 0.18–0.98, far larger.

Other observations:
- At 1.1× the gate holds requests at the router instead of letting them fail (hetero 2306–4472 and hetero_nospill 2422–4462 gated requests, 0 failures); without a gate some connections to the backends fail (`ClientConnectorError`: lp_p2c 143 and 46, hetero_nogate 122 and 279 requests, 1.5–3.3%).
- Data hygiene: the `error` column of per-request CSVs records the backend address of failed connections. These addresses were in 50 committed `*.csv.gz` files of the 12-14/15 runs, missed because `scripts/check_no_cluster_info.sh` used `grep -I`, which skips binary files. All result `*.csv.gz` now have the addresses replaced by `<ip>` (error column only), and the check now also scans `*.gz`. The addresses remain in the git history.

### 2026-12-16 Stage 1.3 results, configuration 6/3

Third attempt, run 04:19–07:25 UTC (`results/fleet/20261216t040839z-fleet`), 6 × 5060 + 3 × 4090 whole cards, load pod on a seventh 5060 node, 11 policies × 0.5 / 0.8 / 1.0 / 1.2 / 1.5 × Λ_max = 47.6 / 76.2 / 95.2 / 114.3 / 142.8 req/s, one seed (all policies get the same arrival sequence at a given load). No vLLM failed; client lag p99 ≤ 5 ms.

Goodput rate (highest load at which every bucket passes; `fleet_report.py`), req/s:

| policy | Strict | Relaxed |
|---|---|---|
| rr | < 47.6 (fails at 0.5×: worst bucket 0.85) | 47.6 |
| p2c | < 47.6 (0.945) | 76.2 |
| prefix | 47.6 (0.5×) | 47.6 |
| lp, lp_admit (random within a type) | 76.2 (0.8×) | 76.2 |
| lp_rr, lp_admit_rr | 76.2 (0.8×) | 76.2 |
| lp_p2c, lp_prefix, lp_admit_p2c, lp_admit_prefix | **95.2 (1.0×)** | 95.2 |

- As on 4/1, the LP split with load-aware choice inside a type (p2c, prefix) meets the strict SLO up to Λ_max, **twice** the best class-unaware policy (prefix 47.6); rr and p2c fail already at 0.5×. The plan's bounds for rr (25.0) and p2c (40.1) are consistent with that (on 4/1 they were conservative).
- Unlike 4/1, rr inside a type fails at 1.0× (worst bucket 0.864, TTFT p99 10 s), while p2c and prefix inside a type pass on the same arrival sequence. The comparison within one arrival sequence is reproducible here: lp_rr and lp_admit_rr route identically below capacity (no rejection) and give 0.864 both; lp and lp_admit give 0.812 and 0.811. Across arrival sequences a pass at exactly 1.0× is not robust (2a with 3 seeds), so the 1.0× verdicts are for this sequence.
- Share sent to the 4090s: LP variants 0.72 (plan: B1 and B4 to the 4090s, B3 52%), rr and prefix 0.33 (3 of 9 cards), p2c 0.49–0.58.
- Above Λ_max no policy passes. SLO-meeting rate (good/s): with admission 45–104 at 1.2× and 75–101 at 1.5× (rejecting 7–8% and 16%); LP without admission 28–36 and 19–26; p2c 64–65 at both.
- Failure mode in overload (descriptive): failed requests are connection errors to the overloaded GPU type (`ClientConnectorError`), not cancellations (`n_cancelled` = 0 in every run). rr and prefix lose 12% of requests on the 5060s already at 0.8× (they put two thirds of the load on the 5060s); LP without admission loses 21–38% at 1.2–1.5×, mostly on the 4090s. On 4/1 overload showed up as cancellations instead; the cause of the difference was not investigated.
- Files: per-request CSVs gzipped with backend addresses in the `error` column replaced by `<ip>`; `report_strict.txt` / `report_relaxed.txt` and `summary_*.csv`.

### 2026-12-16 S3 results on 6/3

Run 07:26–12:58 UTC (`results/fleet/20261216t072653z-fleet`), 96 runs (16 loads × 2 policies × 3 seeds), plan `plan_strict_6x5060_3x4090.json` (Λ_max = 95.22; ν type weights 7.28 / 26.55 for weighted). No vLLM failed, no unsent requests, client lag p99 ≤ 4.5 ms. Same rule as on 4/1: a rate passes when all 3 seeds pass D18 in every bucket; goodput = D2.

| | grid 28.6 → 119.3 req/s (0.3–1.25 × 95.22) | goodput |
|---|---|---|
| Strict, lp | `PPPPPPPPPPPP....` | **81.5** (0.86×) |
| Strict, weighted | `PPPPPPPPPP......` | **67.3** (0.71×) |
| Relaxed, lp | `PPPPPPPPPPPPP...` | 89.7 |
| Relaxed, weighted | `PPPPPPPPPPPPP...` | 89.7 |

- Strict: goodput(lp) / goodput(weighted) = 81.5 / 67.3 = **1.21 ≥ 1.2**, so 6/3 meets S3's criterion, **with no margin**: the two are exactly two grid points apart, the smallest difference the criterion accepts. The grid only bounds the true ratio between 81.5 / 74.1 = 1.10 and 89.7 / 67.3 = 1.33. With 4/1 (1.95) S3 now passes on 2 of 4 configurations; the verdict still needs 12/1 and 12/3.
- How close each edge is: lp at 81.5 passes comfortably (worst bucket B4, p95 TTFT 0.23–0.26 s against 0.5 s) and at 89.7 passes in 2 of 3 seeds (seed 2 fails: worst bucket attainment 0.89). weighted passes 67.3 just inside the deadline (B4 p95 TTFT 0.48–0.50 s) and fails 74.1 in all 3 seeds on B4 TTFT (0.56, 0.51, 0.55 s).
- weighted fails on the longest prompts: speed weighting sends about a third of the B4 requests to the 5060s, where their TTFT is close to the deadline even at the lowest load (seed 0, B4 TTFT on the 5060s p50 / p95: 0.29 / 0.45 s at 0.3×, 0.31 / 0.63 s at 67.3, 0.32 / 0.71 s at 74.1; on the 4090s p95 0.12–0.20 s); lp sends no B4 request to a 5060 (B4 p95 0.22 s at 74.1). This is the mechanism of `docs/model.md` 10.2, the same one as on 4/1.
- The gap is smaller than on 4/1 (1.21 vs 1.95). Descriptive, not tested: on 6/3 the two policies differ less in where they send the load (share to the 4090s, median over runs: lp 0.72, weighted 0.65; on 4/1 0.61 and 0.48), because three 4090s carry two thirds of the ν-weighted load already.
- Relaxed: the two tie (89.7 = 89.7), as on 4/1 and in the 12/03 data.
- Consistent with 1.3 on 6/3 (different arrival sequences): lp passed 0.8× and failed 1.0× there; here it passes 0.86× and passes 0.94× in 2 of 3 seeds.
- Files: per-request CSVs gzipped with backend addresses in the `error` column replaced by `<ip>`; `report_strict.txt` / `report_relaxed.txt`, `summary_strict.csv` / `summary_relaxed.csv` (one row per policy, seed and load).

## 2026-12-16 S3 on 10/1 in place of 12/1 (setup fixed before measuring; a deviation from `docs/model.md` 10.3)

The two remaining 5060 nodes are powered off, so only 10 of the 12 5060s that 12/1 and 12/3 need exist. This entry changes which configurations S3 uses. It is written before any 10/1 data.

**Why the number of cards can be replaced by the ratio.** The LP plan depends only on the ratio of 5060s to 4090s. Regenerating the plans (`fleet_plan.py`, Strict $C$ from `20261215t1000*`, the same command as 1.2; the regenerated 4/1, 6/3, 12/1 and 12/3 plans are identical to the committed ones) gives:

| 5060 / 4090 | ratio | Λ_max | per card | share of each bucket sent to the 4090s (B1, B2, B3, B4) | share of all load to the 4090s, lp / weighted |
|---|---|---|---|---|---|
| 4/1, 8/2, 12/3 | 4 | 42.2 / 84.4 / 126.5 | 8.44 | 1, 0, 0.20, 1 | 0.61 / 0.48 |
| 6/3 | 2 | 95.2 | 10.58 | 1, 0, 0.52, 1 | 0.72 / 0.65 |
| 8/1 | 8 | 63.1 | 7.01 | 0.36, 0, 0, 1 | 0.28 / 0.31 |
| 9/1 | 9 | 68.3 | 6.83 | 0.10, 0, 0, 1 | 0.18 / 0.29 |
| 10/1 | 10 | 72.1 | 6.55 | 0, 0, 0, 0.98 | 0.14 / 0.27 |
| 12/1 | 12 | 77.7 | 5.97 | 0, 0, 0, 0.91 | 0.13 / 0.23 |

- **12/3 is 4/1 at three times the size**: the same plan, Λ_max × 3. `fleet.py` sends Poisson arrivals and both lp and weighted pick a card at random within a GPU type, so at the same multiple of Λ_max every card receives a Poisson stream of the same rate as on 4/1. What 12/3 adds is three times as many requests per p95 (less noise) and a router at three times the rate; it is a replication of 4/1, not a new case. It is **not run and not counted as passing**; this argument is recorded as an explanation only.
- **12/1 is a different case**: the 4090 takes only the longest bucket, and weighted sends more load to the 4090 than lp (the opposite of 4/1 and 6/3). **10/1 has the same plan structure** (the 4090 takes 98% of B4 and nothing else; 12/1: 91%) and nearly the same split between the types; 9/1 already sends part of B1 to the 4090. 10/1 replaces 12/1.

**Setup (10/1).** 10 × 5060 + 1 × 4090, whole cards; the 10 Ready 5060 nodes and one of the 4090 nodes used in 6/3. All ten 5060s carry a vLLM, so the load pod runs on a second 4090 node that has no vLLM (as on 6/3 the load pod's node runs no vLLM; here its GPU type differs, which the load pod does not use). Plan `results/fleet/plan_strict_10x5060_1x4090.json`: Λ_max = 72.09, B4 97.8% to the 4090, everything else to the 5060s; bounds rr 30.6, p2c 34.0; ν type weights 7.28 / 26.55 for weighted.

**S3 on 10/1**: exactly as on 4/1 and 6/3: lp vs weighted, 0.3 × 1.1^k × Λ_max for k = 0..15 (21.6 → 90.3 req/s), 3 seeds per point, 180 s per run, D18 per bucket, D2; Strict for the criterion, Relaxed reported. 10/1 passes when goodput(lp) ≥ 1.2 × goodput(weighted) under Strict. 1.3 is not run on 10/1.

**How S3 will be reported.**
- *S3 as registered in 10.3* (4/1, 6/3, 12/1, 12/3): stays **undecided** while 12/1 and 12/3 are not run.
- *S3 with this deviation* (4/1, 6/3, 10/1 in place of 12/1; 12/3 covered by the argument above only): passes when all three pass, fails when any fails.
- If the two 5060 nodes return, 12/1 is run as registered and reported next to 10/1; neither result replaces the other.

**Schedule.** Start 2026-12-16 23:15 UTC (07:15 +08, after the nodes' 06:00–07:00 +08 automatic-update window), about 5.5 h, so the run ends around 04:45 UTC. The start checks first that the ten 5060s and both 4090s are Ready and have no GPU pods and that the namespace is empty, and does not start otherwise.

### 2026-12-17 S3 results on 10/1 (in place of 12/1)

Run 2026-12-16 23:15 – 2026-12-17 04:59 UTC (`results/fleet/20261216t232316z-fleet`), started by the scheduled script after its pre-flight (all 12 nodes Ready, no GPU pods, namespace empty). 96 runs (16 loads × 2 policies × 3 seeds), no vLLM failed, no unsent requests, no failed request carried a backend address. Client lag p99 ≤ 11.6 ms (≤ 4.5 ms on 6/3; here the load pod ran on a 4090 node). The image pre-pull took 480 s (30 s on 6/3). Setup and rule exactly as pre-registered above.

| | grid 21.6 → 90.3 req/s (0.3–1.25 × 72.09) | goodput |
|---|---|---|
| Strict, lp | `PPPPPPPPPPPP....` | **61.7** (0.86×) |
| Strict, weighted | `PPPPP...........` | **31.7** (0.44×) |
| Relaxed, lp | `PPPPPPPPPPPPPP..` | 74.7 (1.04×) |
| Relaxed, weighted | `PPPPPPPPPPPPP...` | 67.9 (0.94×) |

- Strict: goodput(lp) / goodput(weighted) = 61.7 / 31.7 = **1.95 ≥ 1.2**: 10/1 passes, by seven grid points (the criterion needs two). The grid bounds the true ratio between 61.7 / 34.8 = 1.77 and 67.9 / 31.7 = 2.15.
- weighted fails on B4 (the longest prompts) from 34.8 req/s on, in 2 of 3 seeds there and in all 3 from 42.2 on (B4 p95 TTFT 0.51–0.56 s). It sends more of the total load to the 4090 than lp (median share 0.27 vs 0.14), but picks the type at random, so 72% of B4 requests still go to the 5060s, where B4 p95 TTFT is 0.43 s already at the lowest load (seed 0; 0.13 s on the 4090). lp sends 98% of B4 to the 4090. The same mechanism as on 4/1 and 6/3.
- lp at its edge: passes 61.7 in all seeds (worst bucket attainment 0.97–0.99, alternately B3 on the 5060s and B4 on the 4090), 67.9 in 2 of 3 seeds; from 74.7 on B4 on the single 4090 is the first to fail. Both types run close to their limit at the same load, as the LP plan intends.
- Relaxed: lp 74.7 vs weighted 67.9, one grid point apart (1.10). On 4/1 and 6/3 the two tied under Relaxed; descriptive only, the criterion is the Strict one.
- The ratio equals 4/1's (1.95) and is larger than 6/3's (1.21): the fewer 4090s, the more of the long requests weighted leaves on the 5060s. Descriptive, three configurations.

**S3 verdict.**
- *As registered in `docs/model.md` 10.3* (4/1, 6/3, 12/1, 12/3): **undecided**, 12/1 and 12/3 not run (2 of 4 run, both pass).
- *With the 2026-12-16 deviation* (4/1, 6/3, 10/1 in place of 12/1; 12/3 covered by the argument only): **passes**: 1.95, 1.21 and 1.95, all ≥ 1.2. The 6/3 pass has no margin.

## 2026-12-17 Stage 1.3 on configuration 10/1 (setup fixed before measuring)

HackMD 1.3 asks for four configurations; 4/1 and 6/3 are measured, 12/1 and 12/3 cannot run (10 of 12 5060s exist). 10/1 already replaced 12/1 for S3 (deviation above, 2026-12-16), but 1.3 was not run on it. This entry adds 1.3 on 10/1 under the same deviation. It is written before any 1.3 data on 10/1; the S3 runs on 10/1 (lp and weighted only) are already known and are used below for expectations only.

**Setup**: exactly as S3 on 10/1 for hardware and plan, exactly as 1.3 on 4/1 and 6/3 for policies, loads and reporting.
- 10 × 5060 + 1 × 4090, whole cards, the same nodes as S3 on 10/1 (load pod on a second 4090 node with no vLLM). Plan `results/fleet/plan_strict_10x5060_1x4090.json`: Λ_max = 72.09, B4 97.8% to the 4090, everything else to the 5060s; bounds rr 30.6, p2c 34.0.
- 11 policies (rr, p2c, prefix, lp, lp_rr, lp_p2c, lp_prefix, lp_admit, lp_admit_rr, lp_admit_p2c, lp_admit_prefix) × loads 0.5, 0.8, 1, 1.2, 1.5 × Λ_max (36.0, 57.7, 72.1, 86.5, 108.1 req/s), one seed, 180 s per run + 60 s grace; `fleet_report.py --hackmd 0.5,0.05` (Strict) and `1.5,0.1` (Relaxed). Descriptive comparison, no pass criterion (as in HackMD).
- Reported as *1.3 on 10/1, in place of 12/1*; if the two 5060 nodes return, 12/1 is run as registered and reported next to it.

**Expectations (descriptive, not criteria)**:
- rr and p2c: both plan bounds (30.6, 34.0) are below the lowest load (36.0), so both are expected to fail already at 0.5× (on 6/3 they did too). Their goodput will then read "< 0.5 × Λ_max", a ratio to the LP variants only as a lower bound.
- lp (random inside a type): S3 on 10/1 passed 61.7 in all 3 seeds and 67.9 in 2 of 3, so it should pass 0.8× and probably fail 1.0×.
- Inside a type the choice matters only on the 5060s here (the single 4090 has no choice); with ten 5060s carrying 86% of the load, rr / p2c / prefix inside a type are expected to do at least as well as random, as on 4/1 and 6/3.

**Schedule.** Start 2026-12-17 23:15 UTC (2026-12-18 07:15 +08, after the nodes' 06:00–07:00 +08 automatic-update window), about 3.5 h, ending around 03:00 UTC. The start checks first that the ten 5060s and both 4090s are Ready and have no GPU pods and that the namespace is empty, and does not start otherwise.

## 2026-12-17 Stage 2a on configuration 6/3 with 3 seeds (setup fixed before measuring)

Why: stage 2 has run only on 4/1, where the single 4090 leaves the cross-pool spill (2.1) almost no room; there spill was nearly unused at ≤ 1.0× and spill and gate could not be told apart with 3 seeds. 6/3 has three 4090s, so it is the configuration in which spill has the most room to matter. Written before any stage-2 data on 6/3; 1.3 and S3 on 6/3 are known.

Setup: the 6/3 fleet and plan of 1.3 and S3 (`plan_strict_6x5060_3x4090.json`, Λ_max = 95.22; 6 × 5060 + 3 × 4090 whole cards, the same nodes, load pod on a seventh 5060 node), and the parameters of the 2a 3-seed run on 4/1: policies lp_p2c, hetero, hetero_nospill, hetero_nogate; `HETERO_ARGS="--deadline 0.5"`, other hetero parameters at `DEFAULT_PROFILE`; 180 s + 60 s grace; **SEEDS = 3** (seeds 100·i + s, seed loop outermost).
Loads **0.9, 1.0, 1.1, 1.2 × Λ_max** (85.70 / 95.22 / 104.74 / 114.26 req/s): the three loads of the 4/1 run for comparison, plus 1.2× because on 4/1 spill was used in volume only above capacity. 48 runs, about 3 h.
Reported with `fleet_report.py --hackmd 0.5,0.05` (Strict) and `1.5,0.1` (Relaxed).

Criteria: **R1 (spill), R2 (gate), R3 (pass)** exactly as in the 2026-12-16 entry (complete separation of the three hetero seeds from the three hetero_nospill / hetero_nogate seeds in Strict worst-bucket attainment, per load; a pass needs all three seeds), now at four loads.
Descriptive: spilled and backfilled requests and gated requests per run, compared with 4/1; SLO-meeting rate (good/s) at 1.1× and 1.2×.

Schedule: starts automatically after 1.3 on 10/1 ends with FINISHED and the namespace is empty (expected around 03:00–03:30 UTC on 2026-12-18), with `run_fleet.sh`'s usual checks (nodes Ready, no foreign GPU pods). It does not start if 1.3 on 10/1 did not finish, or after 12:00 UTC (20:00 +08), so it cannot reach the 22:00–23:00 UTC update window.

### 2026-12-18 Stage 1.3 results, configuration 10/1 (in place of 12/1)

Run 2026-12-17 23:15 – 2026-12-18 02:39 UTC (`results/fleet/20261217t231603z-fleet`), started by the scheduled script after its pre-flight (image pre-pull 30 s). 10 × 5060 + 1 × 4090, load pod on a second 4090 node; 11 policies × 0.5 / 0.8 / 1.0 / 1.2 / 1.5 × Λ_max = 36.0 / 57.7 / 72.1 / 86.5 / 108.1 req/s, one seed. No connection errors (no backend address in any CSV), client lag p99 ≤ 9 ms. Setup exactly as pre-registered.

Goodput rate (highest load at which every bucket passes; `fleet_report.py`), req/s:

| policy | Strict | Relaxed |
|---|---|---|
| rr | 36.0 (0.5×) | 57.7 |
| p2c | 36.0 (0.5×) | 72.1 |
| prefix | 57.7 (0.8×) | 57.7 |
| all eight LP variants (lp, lp_rr, lp_p2c, lp_prefix, lp_admit, lp_admit_rr, lp_admit_p2c, lp_admit_prefix) | **57.7 (0.8×)** | 72.1 (1.0×) |

Against the expectations written before the run:
- rr and p2c were expected to fail at 0.5× (plan bounds 30.6 and 34.0 below 36.0); **both pass** (worst bucket 1.000 and 0.961). As on 4/1, the plan's bounds for the class-unaware policies are conservative.
- lp passes 0.8× and fails 1.0×, as expected (S3 on 10/1: lp passed 61.7 in 3 of 3 seeds).
- Choice inside a type: the same Strict goodput as random (57.7). It matters at 1.0× only below the threshold: see the next point.

Observations:
- **No LP variant passes 1.0× under Strict** (on 4/1 and 6/3 those with load-aware choice inside a type did, one seed each). With rr / p2c / prefix inside a type, B1–B3 stay at ≥ 0.974 at 1.0× and **only B4 fails** (0.888–0.915, B4 p95 TTFT 0.50–0.53 s). B4 goes to the single 4090 (97.8%), which runs at exactly its capacity $C$ and has no other card of its type to choose from. With random choice inside a type (lp, lp_admit) every bucket falls to 0.91–0.94.
- **The class-unaware prefix policy ties the LP variants under Strict** (57.7): at 0.8× it keeps every bucket ≥ 0.999 (TPOT p95 36–40 ms against 18–29 ms for the LP variants), while rr fails 0.8× (B4 0.836). The grid cannot separate them: at 1.0× prefix collapses (worst bucket 0.15, TTFT p95 about 9 s, 11.1 SLO-meeting req/s) while the LP variants keep 66.4–71.0. So on 10/1 the LP split's advantage over the best class-unaware policy lies between 0.8× and 1.0×, below this grid's resolution; the goodput ratio reads 1.0 here, against 2.0 on 4/1 and 6/3. Descriptive, not tested: with one 4090 among eleven cards the class-unaware policies leave only 9–18% of the load on the 4090, so the 5060s carry most of it under every policy. Why prefix passes 0.8× and rr does not was not investigated.
- Above Λ_max, admission rejects only B4 at 1.2× (1001 of 2074 B4 requests for lp_admit_rr; 7% of all) and all of B4 plus 4% of B3 at 1.5× (15%). The admission LP then fills the 4090 with short prompts (share to the 4090 0.14 → 0.44), and the SLO-meeting rate is 77–80 req/s at 1.2×, above Λ_max itself, though B4 counts as failed (worst bucket 0.48–0.52). Without admission the LP variants keep 18–30 at 1.2× and < 3 at 1.5×; p2c 17.8 and 19.9.
- Failure mode in overload: cancellations, as on 4/1; no connection errors (on 6/3 connection errors to the overloaded type).
- Files: per-request CSVs gzipped; `report_strict.txt` / `report_relaxed.txt` and `summary_strict.csv` / `summary_relaxed.csv`.

### 2026-12-18 Stage 2a on 6/3 with 3 seeds: results

Run 02:41–05:31 UTC (`results/fleet/20261218t024105z-fleet`), started automatically after 1.3 on 10/1 ended. 48 runs (4 policies × 4 loads × 3 seeds), no cancelled or unsent requests, client lag p99 ≤ 5 ms. Setup exactly as pre-registered.
Worst-bucket attainment under Strict, seeds s0 / s1 / s2 (`summary_strict.csv`):

| policy | 0.9× (85.70) | 1.0× (95.22) | 1.1× (104.74) | 1.2× (114.27) |
|---|---|---|---|---|
| lp_p2c | 0.992 / 0.990 / 0.994 | 0.985 / 0.980 / 0.981 | 0.201 / 0.091 / 0.370 | 0.147 / 0.038 / 0.058 |
| hetero | 0.995 / 0.992 / 0.996 | **0.979 / 0.957 / 0.980** | 0.163 / 0.167 / 0.428 | 0.063 / 0.047 / 0.070 |
| hetero_nospill | 0.997 / 0.991 / 0.993 | 0.988 / 0.964 / 0.979 | 0.172 / 0.117 / 0.445 | 0.127 / 0.044 / 0.081 |
| hetero_nogate | 0.996 / 0.996 / 0.991 | **0.991 / 0.985 / 0.983** | 0.148 / 0.122 / 0.425 | 0.067 / 0.039 / 0.079 |

Pre-registered verdicts:
- **R1 (spill): cannot be told apart with 3 seeds** at all four loads (hetero and hetero_nospill overlap everywhere).
- **R2 (gate)**: cannot be told apart at 0.9×, 1.1× and 1.2×; at **1.0× the three hetero seeds (0.957–0.980) all lie below the three hetero_nogate seeds (0.983–0.991): by the rule, "gate hurts"**. Two caveats, written after seeing the data: in s0 and s2 the gate held **no** request at 1.0× (gated_requests 0, 205, 0), so in two of the three pairs hetero differed from hetero_nogate only by run-to-run variation, not by holding requests; and the rule was applied 16 times here (2 comparisons × 4 loads × 2 directions, 1/20 each under no difference), so about one such separation is expected by chance. Read as the rule's verdict, not as evidence of a gate effect.
- **R3 (pass)**: all four policies pass 0.9× and **1.0×** in all three seeds (Strict and Relaxed); none passes 1.1× or 1.2×. Strict goodput with 3 seeds is **95.22 (1.0×) for all four**. Unlike 4/1 (where seed s0 failed every policy at 1.0×), the 1.0× pass of lp_p2c in the one-seed 1.3 run on 6/3 holds across three arrival sequences.

Descriptive:
- Spill is almost unused on 6/3 too: 0–22 cross-pool requests per run at ≤ 1.1×, 4–197 at 1.2×. The pools often met the spill condition, but the deadline check refused the target (`deadline_block` up to 6375 per run for hetero and hetero_nogate, 0 in two runs at 1.1×: every replica of the other pool was predicted to miss 0.5 s TTFT). The policy does not record which direction was refused.
- Overload fails by connection errors, as in 1.3 on 6/3: 9–23% of requests at 1.1–1.2× for every policy including lp_p2c, 94% of them to the 4090s. Unlike 4/1, the gate does not prevent them (hetero ok 77–91%, lp_p2c 78–90%). The gate holds 0–2620 requests per run at 1.1× and 4438–5513 at 1.2×, and the policies with a gate have the lower SLO-meeting rate at 1.2× (hetero 7.6–18.3, hetero_nospill 5.6–15.1 good/s against hetero_nogate 29.8–32.9 and lp_p2c 28.9–37.7), as on 4/1.
- Conclusion for stage 2 on single-turn load (4/1 and 6/3): up to Λ_max the stage-2 router behaves like the LP split with p2c inside a type and passes where it does; spill and gate add nothing measurable, and above Λ_max the gate lowers the SLO-meeting rate.
- Files: per-request CSVs gzipped with backend addresses in the `error` column replaced by `<ip>` (81,825 cells); `report_strict.txt` / `report_relaxed.txt` and `summary_strict.csv` / `summary_relaxed.csv`.

## 2026-12-18 LP vs prefix on 10/1 on a finer grid with 3 seeds (setup fixed before measuring)

Why: in 1.3 on 10/1 (one seed) the class-unaware prefix policy tied every LP variant under Strict at 0.8× (57.7), and the two separate only at 1.0×, where prefix collapsed and the LP variants failed B4 by a small margin. On 4/1 and 6/3 the LP split doubled the best class-unaware goodput; on 10/1 the 0.8 / 1.0 grid cannot say by how much it wins, if at all. Written after the 1.3 and S3 data on 10/1, before any of this run.

Setup: the 10/1 fleet, nodes and plan of 1.3 and S3 on 10/1 (`plan_strict_10x5060_1x4090.json`, Λ_max = 72.09; 10 × 5060 + 1 × 4090 whole cards, load pod on a second 4090 node). Policies **lp_p2c** (LP split, p2c inside a type; the control of stage 2) and **prefix** (the best class-unaware policy in 1.3 on 10/1). Loads **0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00 × Λ_max** (50.46 / 54.07 / 57.67 / 61.27 / 64.88 / 68.48 / 72.09 req/s), **SEEDS = 3** (`fleet_compare.sh` seed = 100 × load index + s, so the arrival sequences differ from the 1.3 run's), 180 s + 60 s grace. 42 runs, about 2.8 h.

Rule (fixed now):
- A load passes for a policy when all three seeds pass every bucket (the S3 rule), Strict (`--hackmd 0.5,0.05`) for the verdict, Relaxed (`1.5,0.1`) reported. Goodput = the highest passing load on the grid; below 0.70× it reads "< 50.46".
- **L1**: "LP ahead on 10/1" if goodput(lp_p2c) / goodput(prefix) ≥ 1.1 under Strict (at least two grid steps); "tie" if they are within one step; otherwise "LP slightly ahead (one step)" or "prefix ahead". The grid bounds on the true ratio are reported with it.
- Expectations (descriptive): lp_p2c should pass at least 0.85× (S3 on 10/1: lp with random choice inside a type passed 61.7 in 3 of 3 seeds, 67.9 in 2 of 3; p2c inside a type did better than random in 1.3); prefix passed 0.8× in 1.3 with one seed and collapsed at 1.0×, so its edge is expected between 0.75× and 0.95×.

Schedule: start 2026-12-18 23:15 UTC (2026-12-19 07:15 +08, after the 06:00–07:00 +08 update window), about 2.8 h, ending around 02:15 UTC. The start checks first that the ten 5060s and both 4090s are Ready with no GPU pods and the namespace is empty, and does not start otherwise.

## 2026-12-18 Weekend queue: baselines with 3 seeds on 4/1 and 6/3, 2b on 6/3, P23-2 with 3 seeds on 4/1 (setup fixed before measuring)

The user is away for the weekend, so four more runs are queued after the 10/1 finer-grid run, chosen so that none depends on another's result. Each is fixed here before any of its data. Each starts only between 07:00 and 20:00 +08, after the namespace is empty, and after `run_fleet.sh`'s node checks; a run that cannot start is logged NOT STARTED and the queue moves on.

**B, C: the class-unaware baselines with 3 seeds (rule L1 on 4/1 and 6/3).** In 1.3 the LP split doubled the best class-unaware Strict goodput on 4/1 and 6/3, but those baselines were measured with one seed on a 0.3 × Λ_max grid. Policies **p2c** and **prefix** (rr was never better than prefix in 1.3), **SEEDS = 3**, 180 s + 60 s grace, the nodes and plans of the earlier runs:
- B, 4/1 (`plan_strict_4x5060_1x4090.json`, Λ_max = 42.18; 4 × 5060 + 1 × 4090, load pod on a fifth 5060 node): loads 0.45–0.75 × Λ_max in steps of 0.05 (18.98 / 21.09 / 23.20 / 25.31 / 27.42 / 29.52 / 31.63 req/s). 42 runs, about 2.5 h.
- C, 6/3 (`plan_strict_6x5060_3x4090.json`, Λ_max = 95.22; 6 × 5060 + 3 × 4090, load pod on a seventh 5060 node): loads 0.35–0.65 × Λ_max in steps of 0.05 (33.33 / 38.09 / 42.85 / 47.61 / 52.37 / 57.13 / 61.89 req/s). 42 runs, about 2.5 h.
- Rule: a load passes when all three seeds pass every bucket (Strict for the verdict, Relaxed reported); baseline goodput = the higher of p2c and prefix. The LP side is lp_p2c's 3-seed Strict goodput from the 2a 3-seed runs on the same nodes and plan (4/1: 37.96, 0.9×, `20261215t193954z-fleet`; 6/3: 95.22, 1.0×, `20261218t024105z-fleet`), measured on other days. **L1**: "LP ahead" if goodput(lp_p2c) / baseline goodput ≥ 1.1, as for 10/1; the ratio and its grid bounds are reported next to the one-seed 2.0 of 1.3. If a baseline passes the top of its grid, its goodput reads "≥ top" and the ratio is an upper bound.

**D, 2b on 6/3 (replication of the 2.3 predictions on a second configuration).** Exactly the 4/1 2b design: sessions plan `results/fleet/plan_strict_sessions_6x5060_3x4090.json` (new, `fleet_plan.py --sessions profiling/sharegpt_sessions.json --n rtx5060=6,rtx4090=3`, 12-14 capacities; the same command regenerates the committed 4/1 sessions plan exactly; Λ_max = 116.87, bounds rr 41.7, p2c 66.8; B1 and B4 to the 4090s, B2 to the 5060s, B3 77% to the 4090s), `SESSIONS=profiling/sharegpt_sessions.json THINK=5` (60 s preroll), `HETERO_ARGS="--deadline 0.5"`, policies p2c, prefix, lp_p2c, lp_prefix, hetero_noprefix, hetero_nosticky, hetero, loads 0.5 / 0.8 / 1 / 1.2 / 1.5 × Λ_max (nominal 58.43 / 93.50 / 116.87 / 140.24 / 175.30 req/s; closed loop, so the real rate can fall), one seed. 35 runs, about 2.8 h, on the 6/3 nodes.
- P23-1, P23-2 and P23-3 are applied exactly as worded on 2026-12-10, single seed. P23-1's interval [0.15, 0.40] was estimated with 4/1 in mind, so a miss on 6/3 is reported as such but read as a statement about the interval's transfer as much as about the cost model.

**E, P23-2 with 3 seeds on 4/1.** P23-2 failed on 4/1 by a hair at 1.0× with one seed (1.102 vs ≤ 1.10). Policies hetero and hetero_nosticky, the 4/1 sessions plan (Λ_max = 51.77), everything else as in the 4/1 2b run, loads 1.0 and 1.2 × Λ_max (51.77 / 62.12 req/s), **SEEDS = 3** (both policies get the same sessions and arrivals per seed). 12 runs, about 1 h.
- Rule: per seed, ratio = median TTFT of the turns whose `route` contains sticky or migrate, hetero / hetero_nosticky. At each load P23-2 **holds** if all three ratios ≤ 1.10, **fails** if all three > 1.10, otherwise "cannot be told with 3 seeds". The one-seed verdict of 2026-12-15 stays as recorded; this is reported next to it.

**Order and timing.** B then C on 2026-12-19 (+08) right after the 10/1 finer-grid run (expected 10:30–15:45 +08); D at 2026-12-19 23:15 UTC (2026-12-20 07:15 +08), then E (expected to end around 11:30 +08). Nothing runs across the 06:00–07:00 +08 update window.

### 2026-12-19 LP vs prefix on 10/1 on a finer grid: results

Run 2026-12-18 23:16 – 12-19 01:46 UTC (`results/fleet/20261218t231605z-fleet`), started by the scheduled script after its pre-flight. 42 runs (2 policies × 7 loads × 3 seeds), no connection errors, no cancelled or unsent requests. Setup and rule exactly as pre-registered.
Per load, seeds passing under Strict (P = pass) and the worst bucket attainment over the three seeds:

| policy | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 1.00 | goodput Strict | Relaxed |
|---|---|---|---|---|---|---|---|---|---|
| lp_p2c | PPP 0.995 | PPP 0.996 | PPP 0.992 | PPP 0.985 | PPP 0.942 | PPP 0.931 | P.. 0.859 (B4) | **68.48 (0.95×)** | ≥ 72.09 (top of grid) |
| prefix | PPP 1.000 | PPP 0.999 | PPP 0.991 | ... 0.911 (B1) | ... 0.391 | ... 0.142 | ... 0.102 | **57.67 (0.80×)** | 61.27 |

- **L1: LP ahead on 10/1**: 68.48 / 57.67 = **1.19 ≥ 1.1** (two grid steps apart). The grid bounds the true ratio between 68.48 / 61.27 = 1.12 and 72.09 / 57.67 = 1.25.
- As expected, lp_p2c passes 0.85× (in fact 0.95×); at 1.0× it fails 2 of 3 seeds, each on B4 only, the bucket the single 4090 serves at its capacity (as in 1.3). prefix's edge is 0.80×, inside the expected 0.75–0.95×; it fails first on B1 (short prompts, which it sends mostly to the 5060s).
- Compared with 4/1 and 6/3 (≈ 2× in 1.3 with one seed), the LP split gains much less on 10/1 over the best class-unaware policy. Descriptive, not tested: with one 4090 among eleven cards the class-unaware policies put only 9–18% of the load on the 4090, and the LP plan itself sends the 4090 nothing but B4.

### 2026-12-20 Weekend queue: results (B, C, D, E)

All four ran as scheduled (`run_weekend.sh`): B 2026-12-19 01:48–04:15 UTC, C 04:16–06:45, D 23:15 – 12-20 02:01, E 02:02–03:03; every run completed, no vLLM failure. Per-request CSVs gzipped with backend addresses in the `error` column replaced by `<ip>` (B 677, C 287, D 123,103 cells).

**B, C: class-unaware baselines with 3 seeds (L1).** Seeds passing under Strict, worst bucket over the seeds:

| 4/1 (B) | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | goodput Strict | Relaxed |
|---|---|---|---|---|---|---|---|---|---|
| p2c | .P. 0.934 (B4) | .PP 0.947 | .P. 0.928 | ... 0.897 | ... | ... | ... | **< 18.98** | ≥ 31.63 (top) |
| prefix | PPP 1.000 | PPP 1.000 | PPP 0.998 | PPP 0.979 | .PP 0.777 | ... | ... | **25.31 (0.60×)** | 25.31 |

| 6/3 (C) | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | goodput Strict | Relaxed |
|---|---|---|---|---|---|---|---|---|---|
| p2c | PPP 0.973 | PPP 0.965 | PPP 0.963 | ..P 0.948 (B4) | ... | ... | ... | 42.85 (0.45×) | ≥ 61.89 (top) |
| prefix | PPP 1.000 | PPP 1.000 | PPP 1.000 | PPP 0.985 | ... 0.636 | ... | ... | **47.61 (0.50×)** | 47.61 |

- **L1 on 4/1: LP ahead**, lp_p2c 37.96 (0.9×, 2a 3-seed run) / prefix 25.31 = **1.50** (grid bounds 37.96 / 27.42 = 1.38 to 42.18 / 25.31 = 1.67).
- **L1 on 6/3: LP ahead**, lp_p2c 95.22 (1.0×, 2a on 6/3) / prefix 47.61 = **2.00** (bounds 95.22 / 52.37 = 1.82 to 104.74 / 47.61 = 2.20).
- So with 3 seeds and a 0.05 grid the LP split's Strict advantage over the best class-unaware policy is **2.0× on 6/3, 1.5× on 4/1 and 1.19× on 10/1**. The one-seed 2.0 of 1.3 on 4/1 was too high on both sides: prefix holds up to 0.60× (the 1.3 grid jumped from 0.5× to 0.8×), and lp_p2c's 1.0× pass did not hold across seeds (2a 3-seed run).
- p2c on 4/1 fails already at 0.45× in 2 of 3 seeds, always on B4 and just below the threshold (0.93–0.95), while seed s1 passes up to 0.55×: whether p2c passes at low load depends on the arrival sequence (1.3's single seed passed 0.5×). Under Relaxed p2c passes the whole grid on 4/1 and 6/3 and beats prefix; the L1 ranking is a Strict (TTFT p95 ≤ 0.5 s) result.
- The LP side of L1 comes from runs on other days with the same nodes and plan; this is the only cross-run comparison in the rule.

**D: 2b on 6/3 (one seed).** Goodput (Strict and Relaxed alike): hetero, hetero_noprefix, hetero_nosticky, lp_p2c, lp_prefix **93.5 (0.8×)**; p2c and prefix 58.4 (0.5×): the same pattern as 2b on 4/1. No policy passes 1.0×. SLO-meeting rate at 1.0× (real rate 108–112 req/s): lp_prefix 98.1, lp_p2c 89.1, hetero_nosticky 80.6, hetero 80.2, hetero_noprefix 70.4, p2c 61.8, prefix 35.7. The hetero variants' 1.5× rows have client lag p99 > 0.1 s (load generator behind) and are not used.
- **P23-1 fails**: sticky / (sticky + migrate) for hetero is **0.009** at 0.5× (interval [0.15, 0.40]) and 0.003 at 1.2× (not higher). With three 4090s the router almost always migrates the prefix to a 4090 at every load. As pre-registered, the interval was estimated for 4/1; on 6/3 also the second clause (higher at 1.2×) fails, which the interval's transfer does not explain.
- **P23-2 holds, trivially**: median TTFT of the B turns, hetero / hetero_nosticky = 0.0749 / 0.0753 = **0.995** at 1.0× and 0.150 / 0.146 = **1.031** at 1.2× (≤ 1.10). With a sticky share below 1% hetero routes like hetero_nosticky, so this is not evidence that staying helps.
- **P23-3 holds**: vLLM prefix-cache hit rate hetero > hetero_noprefix at every load (0.46 vs 0.27, 0.43 vs 0.24, 0.30 vs 0.16, 0.23 vs 0.12, 0.18 vs 0.09) and prefix > p2c at every load (0.79 vs 0.22, 0.38 vs 0.19, 0.40 vs 0.16, 0.43 vs 0.15, 0.41 vs 0.12), as on 4/1.
- Failed requests are connection errors, as in 1.3 and 2a on 6/3: 2,843 at 0.8× (all from prefix, which fails there; every other policy has 100% ok at 0.8×), then 13,242 / 32,991 / 74,027 at 1.0 / 1.2 / 1.5×.

**E: P23-2 with 3 seeds on 4/1.** Ratio hetero / hetero_nosticky of the median B-turn TTFT, seeds s0 / s1 / s2:
- 1.0× (51.77): 0.0895 / 0.112 = **0.80**, 0.0763 / 0.0783 = **0.97**, 0.1023 / 0.1416 = **0.72** → all ≤ 1.10: **P23-2 holds**.
- 1.2× (62.12): **0.067, 0.166, 0.047** → **holds** (staying avoids the 4090's queue: B-turn median TTFT 0.63–2.31 s for hetero vs 12.7–14.0 s without sticky).
- hetero's sticky share was 0.06–0.18 at 1.0× and 0.28–0.46 at 1.2×. Neither policy passes the SLO at 1.0× (as in 2b on 4/1). The one-seed verdict of 2026-12-15 (fails by a hair, 1.102 at 1.0×) stays recorded; with 3 seeds staying helps or is neutral at both loads on 4/1.
- Together with D: scenario B's stay decision matters on 4/1 (one 4090 that queues) and is almost never taken on 6/3 (three 4090s).
