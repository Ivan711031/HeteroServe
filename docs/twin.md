# Calibrated vLLM step model (twin): predicting SLO capacity before measuring $C$

2026-12-08. Sections 0–3 were written down **before** any calibration and held-out validation (in the same working session and not yet committed, so there is no timestamp evidence; review G6), and the criteria are not changed afterward;
paragraphs marked "post-review revision" were added after the independent review (Section 4) and **before recalibration and before any cluster $C$ data**. The results are written from Section 4 onward.
Code: `analysis/twin.py` (discrete-event, virtual time); the engine is exactly the `Engine` of `serving/fake_vllm.py` (the same scheduling code).

## 0. Problem and contribution

- **Problem**: HackMD 1.1 requires measuring $C_{g,i}$ for each GPU type and each bucket under the Strict / Relaxed SLO. 4 buckets per GPU type × about 10 rates × 5 minutes
  is about 3–4 hours of GPU node time per GPU type; the LP plan and S1/S2 are all waiting on it.
- **Idea**: we already have single-GPU closed-loop sweeps for both GPU types (11/24, 15 classes × 5 concurrency levels, about 2.6 × 10^4 requests per GPU type). Use them to calibrate a
  step model of the vLLM scheduler, run open-loop Poisson in virtual time, and compute $C$ with the same criteria as D18–D19.
- **Prior work**: Vidur (Agrawal et al., arXiv 2405.05465, MLSys 2024) builds an LLM inference simulator from operator-level GPU profiling.
  Our differences: (a) we have only black-box client-side measurements (TTFT, TPOT) and run no operator profiling on the GPU; the model has only 5 parameters,
  solved directly from the sweep medians by "fixed-point linearization" (Section 2); (b) the target is the p95 SLO capacity of HackMD 1.1;
  (c) held-out validation uses real heterogeneous multi-GPU routing results (12/03). Mélange (arXiv 2404.14527) measures SLO throughput directly, with no model.
- **Contribution category**: a tool + validated understanding (if the held-out validation passes). Not a new method. If it fails, where it fails (for example KV full, short prompts at high concurrency) is a result just the same.

## 1. Model

**Engine** (`fake_vllm.Engine`, **approximating** the vLLM 0.29 V1 defaults on these two GPU types; post-review revision): the per-step token budget `max_num_batched_tokens` = 2048;
each request in decode first gets 1 token, and the rest goes to prefill in FCFS order (chunked prefill); `max_num_seqs` = 256;
KV block of 16 tokens; the KV capacity is taken from the `cache_config_info` reported by the server: 82,944 tokens for the 5060 and 595,520 tokens for the 4090;
when KV is insufficient, the request that entered last is preempted (recompute). The first token is emitted in the step in which prefill finishes.
Known differences from the V1 scheduler (review N1, from memory, not checked against the 0.29 source code): V1 has no separate "decode first" handling, does not admit new requests in a step in which it preempted, and also preempts when a prefill chunk cannot get a block; these differences matter only under heavy KV pressure (5060 concurrency ≥ 64, long outputs).

**Time of one step**
$$d=c_0+c_p\,P+c_d\,D+c_a\,K,$$
$P$ = the number of prefill tokens in this step, $D$ = the number of decode requests, $K$ = the sum of the context lengths of the decode requests (the KV to be read).
**Client-side extra time** $o$: the TTFT seen by the client = the in-engine TTFT + $o$; in the closed loop, the next request enters the engine $o$ seconds after the last token of the previous request
(half on the way there, half on the way back). Each GPU type has 5 parameters $\theta=(c_0,c_p,c_d,c_a,o)$.

**Physical expectations** (not used in the fit, only as a sanity check): the KV per token of Qwen2.5-1.5B = 2 × 28 layers × 2 KV heads × 128 × 2 bytes = 28,672 bytes
(KV cache 17.1 GB (4090); 24,564 MiB × 0.85 − 3.1 GB weights ≈ 18.8 GB, and the missing about 1.7 GB is activations etc.; for the 5060 it is also about 1.8 GB; corrected per review N2).
Decode KV reads are bandwidth-bound: $c_a\approx$ 28,672 / bandwidth → 5060 (448 GB/s) 6.4e-8 s, 4090 (1008 GB/s) 2.8e-8 s, a ratio of about 2.25.
$c_0$ must at least read the weights once: 3.09 GB / bandwidth → 5060 ≥ 6.9 ms, 4090 ≥ 3.1 ms.
**Sanity check**: the fitted $c_a$ falls within 0.3–3 times the estimate above, and $c_0$ is not less than 0.8 times the weight-read time. If this fails, the model may still be accurate, but the parameters have no physical meaning, and this must be written down.

**Not included** (fixed in writing, not added later): CUDA graph batch padding (step time is a staircase function of the batch); the quadratic term of prefill attention
(about 10% of the linear part for a whole 3072-token prompt, about 17% for the second chunk, partly absorbed by $c_p$; corrected per review N2); length-dependent server overhead such as detokenization; prefix cache hits (the prompts are random tokens);
Ray Serve's 50 ms stream batching (everything here hits vLLM directly).

## 2. Calibration (development data only)

**Development data**: the two sweeps of 11/24 (`results/profiling/20261124t130112z-sweep-rtx5060`, `20261124t175624z-sweep-rtx4090`),
15 classes × concurrency {1, 4, 16, 64, 128}, using only the steady phase and successful requests; the targets are the median TTFT and TPOT of each point. The simulation follows the closed loop of `profiling/sweep.py`: $c$ workers, $\max(32, 8c)$ requests, the first $c$ requests are ramp, and the last $c$ requests are drain.
~~The medians are insensitive to the known sporadic stalls of 11/24~~ **Wrong** (review W1): in the closed loop the same requests stay synchronized, so a stall during ramp (a 10.3-second DNS timeout) carries over into steady; for 4090 (128, 64, c=16) the measured steady median is 16 ms while the closed-loop twin gives 52 ms, which is the largest TTFT error in T1.

**Post-review revision (written down before recalibration)**: calibration instead sends each request at its **measured send time** (open loop, `start_ts` minus that of the point's first request), not in a closed loop. This removes both the effect of ramp stalls and the phase locking of the deterministic simulation (review G4: in 24 of the 120 points with c > 1, all requests have the same TTFT, whereas the measured p90/p10 is 1.3–4.5 times). This is used only for calibration (development data); the T1 and T2 evaluations follow the closed loop as originally written (the send times carry the measured completion times, so using them for evaluation would leak the answer).

**The revision above failed** (found out only by running it): in the closed-loop sweep, at saturated points the send rate equals the true throughput; when requests are instead sent open-loop at the measured times, as soon as the twin is slightly slower than the real system, the queue grows without bound (critical ρ = 1), and the fixed-point iteration went back and forth 20 times between a "too slow" and a "too fast" parameter set (5060: $c_0$ 9.1 ↔ 2.6 ms, $c_a$ 2.1e-7 ↔ 0) without converging. The results are of no use, and the code has been deleted. Lesson: closed-loop measurements cannot be calibrated with open-loop replay.

**Second revision (run only after being written down)**: return to closed-loop calibration, with two exclusion rules:
1. If the TTFTs in a development point's ramp split into two clusters (some > 5 seconds and some < 1 second, with none at all between 1–5 seconds), and the steady TTFT median is < 1 second (5 seconds = DNS resolver timeout, `docs/research_log.md` 11/25): the whole point is not used (W1). The first version said only "the ramp has > 5 seconds"; when checking the selected points before fitting, it turned out that it also caught real queueing (the 4090's 3072 × 128 requests entering at the same time, where the ramp queues for 8 seconds anyway), so it was changed to the two-cluster condition; this step looked only at the ramp of the development data, and no fit had been run yet.
2. In each iteration, for points whose simulated steady TTFT p90/p10 < 1.02 (c > 1; phase locking of the deterministic simulation), their TTFT rows are not used, while their TPOT rows are still used (G4).
**How to choose between v1 and v2** (looking only at development data): T4 uses v2 only if the parameters of the second revision (v2) converge within 20 iterations, pass the sanity check of Section 1, and have closed-loop development errors (TTFT and TPOT medians, the two GPU types separately) none of which is more than 5% worse than v1; otherwise T4 uses v1. T2 and T3 play no part in the choice.

**Fixed-point linearization**: whenever there are requests, the engine runs step after step without stopping, so a request's in-engine TTFT is exactly the sum of the step times between its arrival and its first token:
$$\mathrm{TTFT}_i=\theta\cdot\big(G(\text{first}_i)-G(\text{arr}_i)\big)+o,\qquad G(t)=\sum_{\text{steps up to }t} f_{\text{step}},\ f=(1,P,D,K),$$
when an arrival falls in the middle of a step, that step is counted by its remaining fraction. TPOT likewise (between the first and the last token, divided by $n-1$).
**Given the schedule of one simulation**, the TTFT and TPOT of each point's median request are linear functions of $\theta$, so:

1. Simulate all development points with the current $\theta_k$; for each point, take the requests whose TTFT falls in the 40th–60th percentile and average their $G$ differences to get one row; the same for TPOT.
   (The average over this band is not exactly the same as the median: it differs by at most 1.18 times, and the median over all points differs by 1.00 times; review N3.)
2. Solve non-negative least squares (relative error: each row divided by the measured value) to get $\theta_{k+1}$.
3. Repeat until the relative change of every parameter is < 1%, at most 20 times. If it does not converge, report the last iteration and the range of the oscillation.

**This is a fixed point of the "fixed schedule" map, not a minimum of the objective function** (review G3): with the schedule fixed, $\partial\mathrm{TTFT}/\partial o=1$, but if the engine is busy when a request arrives, arriving $o/2$ later means waiting that much less, so the true derivative is smaller; moreover, the objective function with re-simulation is sawtooth-shaped. The first 4090 calibration went back and forth between two points (change < 1%).

Starting point: the `fake_vllm` defaults (estimated from the 5060 c=1 measurements), $c_a=0$, $o=0$.

## 3. Predictions and criteria (written down before calibration)

Errors are always $|\ln(\text{simulated}/\text{measured})|$.

- **T1 (development data, descriptive)**: report the median and 90th-percentile errors, listed separately by concurrency; the sanity check of Section 1.
  Post-review revision: also report the signed mean error (per GPU type; review G9), parameters stuck at 0, and the ratio of $c_a$ between the two GPU types (bandwidth ratio 2.25; review G5).
- **T2 (held-out sweeps)**: the high-concurrency sweeps of 11/25: 4090: input {128, 512, 1024} × output {64, 256, 1024} × concurrency {128, 256, 512};
  5060: input 128 × output {64, 256, 1024} × concurrency {128, 256, 512}. Concurrencies 256 and 512 are outside the range of the development data (extrapolation).
  **Pass**: for the median TPOT error, the median over points ≤ ln 1.25; for the median TTFT error, the median over points ≤ ln 1.5.
  **Control**: the "c=1 predictor" (using the measured c=1 value of the same class as the prediction) must have more than twice the error of the twin; if not, this test is too easy, and T2 is only descriptive.
  **Post-review reassessment** (criteria unchanged, results reported against the original criteria): (a) of the 36 points, the 12 at c=128 have the same conditions as the development data, so they are not held out but a test–retest consistency check (review W2); (b) the c=1 predictor is a straw man, and a "saturation baseline" (the 11/24 measured c=128 value × c/128 as TTFT, × min(c,256)/128 as TPOT) also passes on all 36 points (review G1). So c=256 and 512 are reported separately and compared against the saturation baseline.
  **Disclosure** (review G7): the 11/25 sweeps were analyzed on 11/25 (ν̂ retest, `running_max` = 256); the 4090 speed 3.7 of `replay-default` also comes from the ν̂ ratio.
- **T3 (real multi-GPU results of 12/03, held out)**: `results/fleet/20261203t063125z-fleet`, 2 × 5060 + 1 × 4090, 4 policies × 6 rates (12–42 req/s).
  Each request is replayed at its scheduled send time (`sched_s`; the actual delay p99 ≤ 14 ms), with its input/output lengths and the **backend it was actually sent to**, with one twin of the corresponding GPU type per backend; the output is a CSV in the same format as `fleet.py`,
  judged with the same `analysis/fleet_report.py --hackmd` (Strict 0.5,0.05; Relaxed 1.5,0.1).
  **Pass**: (a) of the 48 (policy × rate × SLO) verdicts, ≥ 85% agree with the measurement; and (b) all 8 (policy × SLO) goodput rates are the same as measured or differ by only one grid step,
  with ≥ 6 of them the same. Controls: the agreement rates of all-pass, all-fail, and the uncalibrated `fake_vllm` defaults are all listed.
  **Disclosure**: the aggregates of this data were already seen in the 12/07 recomputation (Strict: RR 12, weighted 18, P2C 18, LP 30; Relaxed: 12, 36, 36, 36),
  so T3 is not a blind test; but calibration does not use it at all, and the criteria were written down before running. The replay uses the actual assignments, so T3 validates the "per-GPU latency model", not the routing policies. $o$ was calibrated on the same-node pod network, while 12/03 used cross-node hostNetwork (review N4).
  **Post-review reassessment** (criteria unchanged): the uncalibrated version also reaches 90% verdict agreement, passing the 85% (review G2); goodput the same in 6/8 is exactly at the threshold, and +3% per-step time makes it fail. So T3 additionally reports the ±3% sensitivity and the continuous p95 error and compares them with the uncalibrated version; the summary no longer uses "verdict agreement" as its headline.
- **T4 (cluster measurement of $C$, the true blind test)**: run the same search as `capacity.py` with the twin (D19, the same seeds, the same Azure bucket mix),
  and before the measurement, write the $C_{\text{twin}}$ of 2 GPU types × 4 buckets × 2 SLOs into Section 5 and commit it.
  **Pass**: among the cells that converged, ≥ 75% have $|\ln(C_{\text{twin}}/C_{\text{measured}})|\le\ln 1.3$. In addition, record the twin's verdicts on S1 and S2 (descriptive).
  **Post-review revision (written down before cluster data; review G8)**:
  - Cells counted: cells in which **both** the twin and the cluster converged; if both sides have $C=0$ it counts as correct, and if only one side is 0 it counts as wrong.
  - Control: $C_{\text{base}}=0.7\,\hat\nu$ (the same for both SLOs; $\hat\nu$ is the saturated throughput weighted by the bucket's output mix, with $1/\hat\nu$ linearly interpolated in length when the representative value is not at a measured input length; `twin.nu_bucket`). **Passing also requires**: the twin's hit fraction is strictly greater than the control's.
  - In `capacity.py`, "at most 12 runs per SLO" was originally counted by `next_rate` as the total over both SLOs (a code bug found by review G8); it was fixed before the cluster measurement (`estimate.next_rate_slo`, `analysis/test_capacity.py` 2b); the twin and the cluster use the same function.
  - $C_{\text{twin}}$ is recomputed with the recalibrated parameters, still starting from the `--start` first published in Section 5 (the cluster commands already use this set).
- **Use** (not a test): on the cluster, `capacity.py --start` uses $0.7\,C_{\text{twin}}$, with only a few rates.

**Verifying the code itself** (Phase 2, before calibration): (i) the rewritten `Engine.step_plan` is identical to the original version step by step under random loads;
(ii) each request's TTFT and TPOT equal $\theta\cdot\Delta G+o$; (iii) at c=1, TTFT and TPOT equal the hand-computed values.

## 4. Results (2026-12-08)

### 4.1 First version (v1, before review; `results/twin/params_v1.json`, `capacity_v1.json`)

Closed-loop calibration, converged at iteration 2: 5060 $\theta$ = (8.51 ms, 91.7 µs, 63.1 µs, 56.7 ns), $o$ = 0; 4090 (4.21 ms, 21.0 µs, 0, 53.9 ns), $o$ = 4.3 ms.
T1: median TTFT error 5060 ×1.11, 4090 ×1.33; T2 passes (×1.30 / ×1.10); T3 passes (verdicts 46/48, goodput the same 6/8, within one step 8/8).

### 4.2 Independent review (Phase 2, an agent that was not involved, able to re-run everything)

Confirmed correct: $\mathrm{TTFT}-o=\theta\cdot\Delta G$ holds request by request (including mid-step arrivals and the closed-loop $o/2$, maximum relative error 6.6e-13); the closed loop is the same as `sweep.py`;
the capacity search is the same as `capacity.py`; the replay is the same as `fleet.py`; the rewritten engine is the same as the old version on 3000 random configurations; calibration reads only the 11/24 files.

| # | Finding | Action |
|---|---|---|
| W1 | "The medians are insensitive to ramp stalls" is wrong: the closed loop carries over the ramp's synchronization, and 4090 (128,64,16) is the largest error in T1 | Corrected in Section 2; calibration exclusion rule 1 |
| W2 | T2's c=128 points have the same conditions as the development data and are not held out | Reported separately (test–retest consistency) |
| G1 | T2's control (c=1) is a straw man; the saturation baseline also passes on all 36 points | Extrapolated points compared against the saturation baseline |
| G2 | T3 has no discriminating power (uncalibrated 90% also passes 85%); goodput 6/8 is exactly at the threshold, and +3% makes it fail | Report sensitivity and continuous error; the summary does not use "verdict agreement" |
| G3 | Calibration is a fixed point of the "fixed schedule map", not a minimum; the 4090 goes back and forth between two points | Section 2 rewritten |
| G4 | Phase locking of the deterministic closed loop: in 24/120 points all requests have the same TTFT | Calibration exclusion rule 2 |
| G5 | The sanity check is too loose; the $c_a$ ratio between the two GPU types is 1.05 (bandwidth ratio 2.25); some parameters are stuck at 0 | Added to the report |
| G6 | Sections 0–3 have no commit timestamp | Noted in line 0; the T4 predictions are committed before cluster data |
| G7 | The 11/25 data had been analyzed before, not disclosed | Added in Section 3 |
| G8 | T4 has no control and an unclear scope; **`capacity.py`'s "12 runs per SLO" was counted as the total over both SLOs (code bug)** | Control and scope written down; `estimate.next_rate_slo` fixed and a test added |
| G9 | Only absolute errors are reported, hiding the one-sided underestimation of the 4090 TTFT | Signed bias added |
| N1–N6 | "Follows V1" claimed too much, two numbers computed wrongly, band average ≠ median, replay uses `sched_s`, timeout semantics, engine test did not compare `features`/`apply` | All fixed accordingly |

### 4.3 Post-review revisions: the first failed, the second (v2)

- The open-loop calibration at the measured send times **failed** (Section 2): at saturated points the send rate equals the true throughput, and the fixed-point iteration went back and forth between two parameter sets.
- Second revision (closed loop + two exclusion rules, run only after being written down): rule 1 excludes only 4090 (128,64,16) (exactly the DNS stall recorded on 11/25); rule 2 excludes the TTFT rows of 10–14 points in each iteration.
  Converged at iterations 2–4.

| | $c_0$ | $c_p$ | $c_d$ | $c_a$ | $o$ |
|---|---|---|---|---|---|
| 5060 v2 | 8.51 ms | 95.1 µs/token | 61.9 µs/request | 49.7 ns/token | 0 (stuck at 0) |
| 4090 v2 | 4.23 ms | 20.0 µs/token | 0 (stuck at 0) | 54.9 ns/token | 7.9 ms |

- The sanity check passes: the 5060's $c_a$ is 0.78 times the bandwidth estimate and the 4090's is 1.93 times; both $c_0$ values are greater than the weight-read time.
  **The $c_a$ ratio between the two GPU types is 0.91, while the bandwidth ratio is 2.25**: the 5060's decode KV reads are roughly bandwidth-bound, the 4090's are not (the cost per context token is twice what bandwidth predicts; not investigated).
- **v1 / v2 choice (the rule of Section 2, looking only at development data) → v2**: both converged and both pass the sanity check; closed-loop development error 5060 TTFT ×1.14 (v1 ×1.11, a difference of 2.7% < 5%),
  TPOT ×1.05 (same); 4090 TTFT ×1.15 (v1 ×1.33), TPOT ×1.08 (v1 ×1.07).

**T1 of v2 (development, closed loop)**:

| | Median TTFT error (90%) | TTFT bias | Median TPOT error (90%) | TPOT bias |
|---|---|---|---|---|
| 5060 | ×1.14 (×1.32) | −0.03 | ×1.05 (×1.11) | +0.01 |
| 4090 | ×1.15 (×1.79) | −0.08 | ×1.08 (×1.16) | −0.01 |

Bias = the mean of ln(simulated/measured). The 4090's TTFT bias at concurrency 64 and 128 is −0.22 and −0.39: **at high concurrency the twin underestimates the 4090's TTFT**.

**T2 of v2 → passes** (by the original criteria): 36 points, TTFT ×1.25, TPOT ×1.14; c=1 predictor ×23.9, ×4.98.

| Subset | twin TTFT | twin TPOT | Saturation baseline TTFT | Saturation baseline TPOT |
|---|---|---|---|---|
| c=128 (12 points, same conditions as development) | ×1.33 | ×1.07 | ×1.01 | ×1.00 |
| c=256, 512 (24 points, extrapolation) | **×1.21** | ×1.15 | ×2.60 | **×1.09** |

Under extrapolation, the twin's TTFT is much better than the saturation baseline, and its TPOT slightly worse. The 4090 c=256 TTFT is still ×2.08 (bias −0.59).

**T3 of v2 → fails** (by the original criteria): verdict agreement 45/48 (94%); goodput the same 5/8 (threshold 6), within one step 7/8 (threshold 8).
The miss is Strict weighted: the twin already judges it as failing at the lowest rate, 12 req/s (2048 bucket p95 TTFT simulated 0.509 s, 2% over 0.5 s; measured 0.356 s), while the measured goodput is 18.

| Version | Verdict agreement | Goodput the same / within one step | T3 | Median p95 TTFT error (90%) | p95 TPOT |
|---|---|---|---|---|---|
| v1 | 46/48 | 6 / 8 | passes | ×1.12 (×1.42) | ×1.08 |
| v2 | 45/48 | 5 / 7 | fails | ×1.18 (×1.39) | ×1.07 |
| v2 × 0.97 | 46/48 | 6 / 8 | passes | ×1.14 (×1.46) | ×1.09 |
| v2 × 1.03 | 45/48 | 5 / 7 | fails | ×1.24 (×1.47) | ×1.10 |
| uncalibrated | 43/48 | 5 / 6 | fails | ×1.11 (×23.7) | ×1.39 |

**Conclusion**: T3's "verdict"-level criterion sits at the edge of the threshold and flips with ±3% per-step time; neither "v1 passes" nor "v2 fails" is a robust conclusion.
The continuous p95 error (103 cells, median ×1.1–1.2, 90% ×1.4) is a more credible description: **the twin gets each bucket's p95 roughly to within 20%,
but cannot be used to judge cells within 10% of the threshold**. The uncalibrated version has a similar median; the difference is in overload (90%: ×23.7) and TPOT.

## 5. T4: $C_{\text{twin}}$ published before the cluster measurement (v2; req/s)

`python analysis/twin.py capacity` (`results/twin/capacity.json`): the same D18–D19 as `capacity.py` (including the fixed 12 runs per SLO),
the Azure conv bucket mix, seed 0, 300 seconds per rate; `--start` is the set in the cluster command of `docs/status.md` (0.7 × the Strict $C$ of v1), and both sides use the same rate grid.

| Bucket | 5060 Strict | 5060 Relaxed | 4090 Strict | 4090 Relaxed | Control 5060 | Control 4090 | Ratio Strict | Ratio Relaxed |
|---|---|---|---|---|---|---|---|---|
| B1 (256) | 23.4 | 26.6 | 114.1 | 117.0 | 18.5 | 71.3 | 4.88 | 4.41 |
| B2 (768) | 7.65 | 8.04 | 33.6 | 34.5 | 5.85 | 21.1 | 4.40 | 4.29 |
| B3 (1536) | 2.83 | 3.84 | 16.5 | 17.4 | 2.98 | 11.1 | 5.82 | 4.52 |
| B4 (3072) | 0.328 | 2.04 | 10.35 | 12.05 | 2.11 | 7.93 | 31.5 | 5.92 |

Control = $0.7\,\hat\nu$ (the same for both SLOs). All 16 cells converged. Difference from the v1 predictions (`capacity_v1.json`): 5060 B4 Strict 0.434 → 0.328 (−24%), all others ≤ 10%.
**5060 B4 Strict is especially unstable**: the c=1 TTFT is already 55% of the threshold, so $C$ is very sensitive to the per-step time (the "deadline slack" of `docs/model.md` 10.2), and this cell is expected to have the largest prediction error.

**The twin's verdicts on `docs/model.md` 10.3 (descriptive, not counted)**:
- S1: $r_{B4}/r_{B1}$ = 6.46 ≥ 2.0, but B1→B2 drops 9.8% (> the 5% allowed) → **the twin predicts that S1's monotonicity will fail**.
  Cause: the 5060's B1 and B2 under Strict exceed on **TPOT** first (at the first failing rate, TPOT 54.5 and 50.1 ms, TTFT 0.21 and 0.44 s); the 4090's B1 and B2 reach throughput saturation (TTFT jumps to 1.4 s).
- S1b: the 5060's B3 and B4 both fail first on TTFT (0.503 and 0.501 s; TPOT 31 and 15 ms) → holds.
- S2: Strict 6.46 ≥ 1.5 × Relaxed 1.34 → holds.
- The M/D/1 closed-form model of `docs/model.md` 10.2 predicted in advance $r_{B4}/r_{B1}$ ≈ 4.1 (Strict) and ≈ 1.25 (Relaxed); twin v2 gives 6.46 and 1.34 (v1 gives 4.78 and 1.41). The direction and order of magnitude agree.

**Cluster measurement time**: the twin's search needs 43 runs for the 5060 and 39 runs for the 4090 (about 5.5 minutes each); running both GPU types at the same time takes about 4 hours.

### 5.1 T4 result (cluster, 2026-12-14): **passes, at the threshold**

All 16 cells converged on both sides. Hits ($|\ln(C_{\text{twin}}/C)|\le\ln 1.3$): twin **12/16 = 0.75** (needed ≥ 0.75), control 10/16 = 0.62 (needed strictly fewer) → passes.

| Bucket | 5060 Strict | 5060 Relaxed | 4090 Strict | 4090 Relaxed |
|---|---|---|---|---|
| B1 (256) | 20.6 (twin +13%) | 21.7 (+22%) | 84.2 (**+36%** ✗) | 84.2 (**+39%** ✗) |
| B2 (768) | 7.27 (+5%) | 7.65 (+5%) | 26.1 (+29%) | 26.1 (**+32%** ✗) |
| B3 (1536) | 3.56 (−20%) | 3.94 (−3%) | 14.5 (+14%) | 14.5 (+19%) |
| B4 (3072) | 0.619 (**−47%** ✗) | 2.31 (−12%) | 9.84 (+5%) | 10.9 (+11%) |

Misses: the 4090 at short inputs and high rates (the twin overestimates C by 29–39%, consistent with the underestimated 4090 TTFT at high concurrency in T1/T2 and the missing API-server CPU cost, Section 6), and 5060 B4 Strict, which Section 5 flagged as the most sensitive cell. Search length: 39 runs (5060) and 29 (4090) vs the twin's 43 and 39.

## 6. Limitations

- The model has only the GPU step time; the API server's CPU overhead, the network, and Ray Serve's stream batching are not in it. The underestimated 4090 TTFT at high concurrency (T1, T2) may be exactly this.
- The engine only approximates V1 scheduling (Section 1); it differs under heavy KV pressure.
- The parameters are calibrated with the vLLM settings of 11/24; changing the vLLM version, `max_num_batched_tokens`, quantization, or the model requires recalibration.
- T3 validates "the per-GPU latency given the assignment", not the routing policy itself.
- Random prompts, no prefix cache hits.
- Deterministic simulation: the closed loop phase-locks (excluded during calibration); open-loop Poisson arrivals do not.
