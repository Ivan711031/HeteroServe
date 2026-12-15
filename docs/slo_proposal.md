# SLO threshold proposal (historical)

> **Historical (2026-11-24)**: proposal A was used only for the 12/03 fleet run. All later work uses the HackMD's p95-per-bucket thresholds, Strict (TTFT 0.5 s / TPOT 50 ms) and Relaxed (1.5 s / 100 ms) (`docs/model.md` 10.1, `analysis/estimate.py` D18, `fleet_report.py --hackmd`). Kept for the record; the body is unchanged.

Proposed 2026-11-24. **Please decide before anyone looks at the sweep latency numbers**; once decided, record it in `docs/research_log.md` and in Section 5.4 of `docs/model.md`, and do not change it afterwards.

## What needs to be decided

The SLO capacity μ in Section 5 of `docs/model.md` (the maximum Poisson arrival rate that each GPU type can sustain under the SLO, for each class) needs three numbers:

- $T_{\text{TTFT}}$: the upper limit on first-token latency;
- $T_{\text{TPOT}}$: the upper limit on the mean interval between subsequent tokens, (last token − first token) / (number of output tokens − 1), the same as the NVIDIA AIPerf definition;
- $\alpha$: the fraction of requests in a class that must satisfy both thresholds **simultaneously**. Failed requests count as not satisfying them (`analysis/estimate.py` D3).

These three numbers affect only μ̂ and check C1. P1–P8 use the saturated throughput ν and are not affected, so the smoke test and the sweep can run first; but it is best to decide before looking at the sweep latency numbers, to avoid picking thresholds after the fact.

## Recommendation

**Primary (confirmatory, used to compute μ̂ and C1): "chat" tier**

| Item | Value | Basis |
|---|---|---|
| $T_{\text{TPOT}}$ | **100 ms** (same for all classes) | The TPOT limit of MLPerf Llama3.1-8B conversational; DynamoLLM's TBT. Human reading speed is about 238 words/min ≈ 190 ms/token, so 100 ms leaves about 2x margin |
| $T_{\text{TTFT}}(L)$ | **max(1 s, L / 1536 token/s)**, L = input length | 1 s is Nielsen's "does not interrupt the flow of thought" limit; at 3072 tokens it = 2 s, equal to the TTFT of MLPerf Llama3.1-8B conversational |
| $\alpha$ | **0.9** (computed separately for each class) | DistServe, SLOs-Serve, and Vidur (TTFT) all use 90%. 0.99 needs many samples to be accurate; see below |

$T_{\text{TTFT}}$ grows with input length because a single threshold applied to both 128-token and 3072-token requests is either too loose for the short ones or too strict for the long ones. DynamoLLM (which also uses the Azure conversation trace) uses three tiers by input size, 250 / 400 / 2000 ms; Andes uses "a budget based on prefill speed, at least 1 s". Here we use the latter form, because input lengths are continuous when the trace is replayed, and a formula is simpler than tiers.

$T_{\text{TTFT}}$ for each input length:

| Input L | 128 | 512 | 1024 | 1536 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|---|---|
| $T_{\text{TTFT}}$ | 1.0 s | 1.0 s | 1.0 s | 1.0 s | 1.33 s | 2.0 s | 2.67 s |

**Also reported (descriptive, not used for judging, computed from the same data)**

- **Interactive tier**: $T_{\text{TPOT}}$ = 30 ms, $T_{\text{TTFT}}(L)$ = max(0.5 s, L / 6144 token/s), i.e. 0.5 s up to 3072 tokens. Corresponds to MLPerf Llama3.1-8B interactive (500 ms / 30 ms).
- **$\alpha$ = 0.99**.

Both are stricter than the primary setting, so they fail the SLO earlier within the same rate sweep, and no separate experiment is needed; if they already fail at the lowest rate, report "below the lowest rate".

## Why these choices

1. **Both GPU types use the same set of thresholds**. The SLO is a promise to users and cannot be relaxed because a GPU is slower. If thresholds were set as multiples of each GPU's unloaded latency (the approach of Splitwise and SLOs-Serve), the slower GPU would get looser thresholds, and its μ would look better instead. When Splitwise and ThunderServe use multiples, they also compute them against the same reference GPU (A100).
2. **Use absolute thresholds**, so the results can be compared directly with MLPerf. MLPerf's Server scenario also uses Poisson arrivals and reports "the maximum Poisson rate that can be sustained", the same kind of quantity as our μ. The difference is that MLPerf checks the P99 of TTFT and the P99 of TPOT **separately**, while we require each request to satisfy both **simultaneously** (as in Scorpio), which is stricter; this must be noted when citing.
3. **The 8B thresholds are on the loose side for 1.5B**. On GPUs of the same class, 1.5B is at least as fast as 8B, so when unloaded it is mostly far below the thresholds; violations come mainly from queueing and from interference between prefill and decode. This is exactly what we want to measure.
4. **If a GPU type already exceeds the thresholds when unloaded** (for example, the 5060 running (3072, 64)), then μ for that (GPU, class) is 0. This is a valid result; the LP in `analysis/upper_bound.py` can handle the case where capacity is 0, so there is no need to change the thresholds because of it.
5. **Sample size**: each rate runs for 300 seconds, giving about 300λ requests at rate λ. At λ = 1 req/s that is 300 requests, and the standard error of the attainment rate is about $\sqrt{0.9\times0.1/300}\approx0.017$; with α = 0.99, only about 3 requests of the same sample fall in the tail, so it is treated only as a descriptive result. The number of requests at each rate point is reported together with the results.

## Other options

| Option | $T_{\text{TTFT}}$ | $T_{\text{TPOT}}$ | $\alpha$ | When to choose |
|---|---|---|---|---|
| **A. Chat (recommended)** | max(1 s, L/1536) | 100 ms | 0.9 | General chat service; can be compared with MLPerf 8B conversational |
| B. Interactive | max(0.5 s, L/6144) | 30 ms | 0.9 | To emphasize low latency; 1.5B on the 5060 may fail to meet it under most loads |
| C. Reading speed | max(2 s, L/1024) | 200 ms | 0.9 | Only aims to keep up with reading speed (about 190 ms/token); the thresholds are loose, μ will be close to ν, and the SLO has less effect |
| D. MLPerf as is | 2 s (independent of length) | 100 ms | P99, the two thresholds checked separately | To compare directly with MLPerf's numbers; but the TTFT of short inputs is almost never violated |

## What the team needs to reply

1. Choose A / B / C / D, or propose other values;
2. Whether you agree that $T_{\text{TTFT}}$ grows with input length (A, B, and C all do);
3. Whether you agree that the interactive tier and α = 0.99 are only descriptive results.

After the decision:
- Record it in the research log and in Section 5.4 of `docs/model.md`;
- Change the attainment rate in `analysis/estimate.py` to accept $T_{\text{TTFT}}(L)$ (currently a single value), and add tests.

## Sources (all opened and checked)

- MLPerf Inference: `loadgen/mlperf.conf` in `mlcommons/inference` (`llama3_1-8b.Server.ttft_latency = 2000`, `tpot_latency = 100`; interactive 500 / 30; `*.Server.target_latency_percentile = 99`) and `inference_rules.adoc` in `mlcommons/inference_policies`.
- DistServe, arXiv 2401.09670 (chat: OPT-13B 0.25 s / 0.1 s, 90% attainment rate).
- Splitwise, arXiv 2311.18677 (defined as multiples of an unloaded DGX-A100, P50 / P90 / P99).
- Sarathi-Serve, arXiv 2403.02310 (P99 TBT, 5x and 25x the unloaded value).
- DynamoLLM, arXiv 2408.00741 (Azure conversation trace, 250 / 400 / 2000 ms by input size, TBT 100 ms).
- Mélange, arXiv 2404.14527 (mean TPOT 40 / 120 ms).
- Scorpio, arXiv 2505.23022 (each request satisfies TTFT and TPOT simultaneously).
- SLOs-Serve, arXiv 2504.08784 (TTFT at 3 / 5 times the unloaded value, TPOT 50 / 100 ms, 90%).
- ThunderServe, arXiv 2502.09334 (heterogeneous cloud GPUs, defined as multiples of A100 latency).
- Vidur, arXiv 2405.05465 (P90 TTFT 2 s, P99 TBT 200 ms).
- Andes, arXiv 2404.16283 (TTFT budget based on input length, at least 1 s).
- J. Nielsen, *Usability Engineering*, 1993: the 0.1 s / 1 s / 10 s response-time limits (nngroup.com/articles/response-times-3-important-limits/).
- M. Brysbaert, "How many words do we read per minute?", *J. Memory and Language* 109:104047, 2019 (silent reading about 238 words/min). The conversion to tokens uses OpenAI's rule of thumb "1 token ≈ 3/4 of an English word"; the ratio for Qwen2.5 was not measured.
