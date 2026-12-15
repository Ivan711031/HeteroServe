# Response to the 11/24 notes (2026-11-25)

> **Historical**: the answers here were carried into `docs/model.md` v3. Items it leaves open ("μ̂ has to wait", KV / token load / prefix not done, P6/P7, Ray Serve latency) were all done later; outcomes are in `docs/research_log.md` and `docs/status.md`. Kept for the record; the body is unchanged.

Original notes: [survey_vincentCH.md](survey_vincentCH.md) (HackMD captured 2026-11-25).
**The HackMD is the authoritative definition of the project**; where content in the repo conflicts with it (the old `docs/model.md`, now `docs/model_v2_nu.md`; `docs/router.md`, `research/directions.md`), the HackMD takes precedence, and it is the repo that has to change.
All numbers below come from Ivan's sweep and smoke tests; there are no new measurements.

## Where the repo disagrees with the HackMD

- What the HackMD wants: **SLO is a hard constraint**, and some quantity is maximized subject to meeting the SLO; the LP coefficients are measured as in Cauchy, as "how much each GPU type can sustain for each request class under the SLO".
- The repo's old `docs/model.md` (now `docs/model_v2_nu.md`) misunderstood this and had it backwards: its main line was **the maximum throughput ignoring SLO** (ν̂, closed-loop, driven to saturation), and the SLO version (Λ_static, with coefficients μ) served only as a reference value.
  At saturation the latency far exceeds any SLO (e.g. 5060, in=3072/out=1024, c=128 has a median TTFT of 120 seconds), so ν̂ cannot answer the question in the notes.
- `research/directions.md` then moved the focus to distributed systems (stale state, fault tolerance), even farther from the core of the notes. That part is now treated as a side topic.

## Answers, question by question

**1. What happens with a homogeneous scheduler on 12 small GPUs + 3 large GPUs**

Across the 8 request classes that were measured to saturation on both sides, the 4090 is 3.4–3.9 times faster than the 5060. The following looks only at throughput, with no SLO yet:
- Even allocation (round-robin): each GPU gets 1/15 of the traffic, the 5060s fill up first, and overall only 63–68% of the capacity is used.
- Ray Serve default (randomly pick 2 of the 15 replicas and choose the one with the shorter queue): the probability that both picks are 5060s is 63%, and these requests cannot reach a 4090. The upper limit is about 80–86% of the capacity.
- Once the KV on the 8 GB GPUs is full, latency explodes: the 120-second example above.
- How much is lost under SLO has to wait until μ̂ is measured.

**2. Without monetary cost, what to maximize under SLO**

- Suggested primary objective: **the maximum request rate under SLO** (goodput), i.e. the maximum arrival rate the cluster can sustain while every request class meets its SLO. With fixed hardware and no rent, this is "how much work this set of GPUs can do".
- If a "cost" is wanted: use measured power (W) as the price, and ask "to sustain a given traffic level while meeting the SLO, which GPUs at minimum need to be turned on, and how many watts are used". There is no need to assume a price ourselves.
- Both are the same LP, with only the objective function changed.

**3. How to build the LP (Cauchy's approach)**

- First measure μ_{g,c}: on one GPU of type g, send Poisson requests of class c only, increase the rate step by step, and find the maximum rate at which "attainment ≥ α". The code is already written (`mu_hat` in `analysis/estimate.py`), but the SLO thresholds must be set first (`docs/slo_proposal.md`).
- LP (x_{g,c} = fraction of class c sent to GPU type g, p_c = fraction of class c in the workload, N_g = number of GPUs):

  max λ, subject to: for each GPU type g, Σ_c λ·p_c·x_{g,c} / μ_{g,c} ≤ N_g; for each class c, Σ_g x_{g,c} = 1; x ≥ 0.

  The code already exists (`solve` in `analysis/upper_bound.py`); previously ν was simply plugged into it, and plugging in μ instead is enough.
- The problem of too many parameters: static factors (input and output length) go into the class c; real-time factors (queueing, remaining KV, token load, prefix) do not go into the LP and are left to the real-time rule for "which GPU to pick within the same GPU type". The LP decides the proportions; the real-time rule handles fluctuations.
- To verify first: when different classes are mixed, whether SLO capacities still add up linearly (`docs/model.md` Section 6 Q1). If they do not, the LP is only an approximation.

**4. Factors affecting allocation**

| Factor | Which layer it goes in | Status |
|---|---|---|
| Input length | LP class | The sweep has 5 grid points |
| Output length | LP class (must be predictable) | Before experiments we can compute how much more load could at most be sustained with "perfect knowledge of the output length" (`docs/router.md` Proposition R3), and then decide whether prediction is worth doing |
| Number of queued requests | Real-time rule | Ray uses it by default; with multiple routers the value each one sees is stale, and in the local experiment P99 became 1.8 times higher (`docs/router.md` Section 9) |
| Remaining KV | Real-time rule | vLLM's /metrics has KV usage; not done yet |
| Token-level load | Real-time rule | Not done yet |
| prefix cache | Real-time rule | The Azure trace only has token counts and no text, so the effect of prefixes cannot be measured; doing it would require switching to another dataset |

**5. Is it reasonable for HAMi to slice the 4090 into 3 parts**

- Smoke test (P5): the KV of a whole 4090 is 595,520 tokens; the 3 slices total 285,456, **52% less**, because each vLLM pod has a fixed overhead of 4.26 GiB. Compute, meanwhile, is shared by the 3 slices on the same GPU.
- Slicing helps only when "the scheduler is not changed": it lets even allocation and Ray's default P2C make use of the large GPU (`docs/model.md` Section 7). The cost is the KV loss above. Whether to continue measuring (P6, P7) is for the team to decide.

**6. Ray Serve's own latency**

- Agreed that it needs to be measured. The shortest single-request TTFT on the 5060 is about 21 ms (in=128); if Ray's extra hop takes a few milliseconds, that is more than 1/10 of it.
- Suggestion: on the same vLLM pod, run once by hitting it directly and once through Ray Serve, 200 requests per class at c=1, and compare the difference in TTFT.

## How to change things from here

- Done (2026-11-25): `docs/model.md` was rewritten as v3 following the HackMD (the μ LP, predictions Q1–Q4); the old version is kept as `docs/model_v2_nu.md`, and its ν part (P1, P2, etc.) serves as the explanation of "why the capacity is what it is".
- Future documents should answer the questions above first, and put derivations in an appendix.

## For the team to decide

1. Objective: the maximum request rate under SLO (recommended), or the power version.
2. SLO thresholds (`docs/slo_proposal.md`). μ̂ has to wait for this decision.
3. Whether to continue with HAMi slicing.
