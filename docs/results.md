# Experiment results

[System architecture](../README.md#architecture) · [Run index](#run-index) · [Decision rules](research_log.md) · [Grafana gallery](../monitoring/README.md#dashboard-gallery)

We tested how much traffic a mixed GPU fleet could sustain within a latency budget. **6/3** means six RTX 5060s and three RTX 4090s. Each GPU served a full Qwen2.5-1.5B-Instruct replica with vLLM 0.29. The single-turn workload used synthetic prompts with lengths drawn from an Azure conversation trace. The multi-turn tests used ShareGPT session lengths.

## Strict goodput

The main comparison uses three arrival seeds per tested rate. **LP + P2C** picks a GPU type by prompt length, then chooses the less busy of two replicas in that pool. **Prefix affinity** prioritizes a cached prefix without using a length class. It was the strongest length-unaware baseline. The [fleet harness](../profiling/fleet.py) approximates Ray's prefix policy using 16-token blocks and local in-flight counts.

| 5060 / 4090 | LP + P2C (req/s) | Prefix affinity (req/s) | Ratio | Load-grid bounds |
|---|---:|---:|---:|---:|
| 6/3 | [95.22](../results/fleet/20261218t024105z-fleet/summary_strict.csv) | [47.61](../results/fleet/20261219t041636z-fleet/summary_strict.csv) | **2.00×** | 1.82–2.20 |
| 4/1 | [37.96](../results/fleet/20261215t193954z-fleet/summary_strict.csv) | [25.31](../results/fleet/20261219t014802z-fleet/summary_strict.csv) | **1.50×** | 1.38–1.67 |
| 10/1 | [68.48](../results/fleet/20261218t231605z-fleet/summary_strict.csv) | [57.67](../results/fleet/20261218t231605z-fleet/summary_strict.csv) | **1.19×** | 1.12–1.25 |

All three ratios passed the preregistered L1 threshold of 1.10×. The bounds reflect the spacing of tested loads. They are **not confidence intervals**. For example, on 6/3 the next failing rates were 104.74 and 52.37 req/s. The lower bound is 95.22 / 52.37 and the upper bound is 104.74 / 47.61.

On 4/1 and 6/3 the LP results came from the three-seed dynamic-policy runs. The baseline sweeps used the same nodes and plans on different days. Both 10/1 policies ran in the same sweep.

The [archived class presentation](https://github.com/Ivan711031/HeteroServe/tree/1f19e419e123bfcac3a5c97dad68ab475978cfd4/presentation) used one seed and reported a 2× gain on 4/1 and a tie on 10/1. With three seeds, those gains were **1.50×** and **1.19×**. Only 6/3 sustained **2.00×** the baseline load.

### What counts as a pass

- **Strict** requires p95 time to first token (TTFT) ≤ 500 ms and p95 time per output token (TPOT) ≤ 50 ms in every bucket. **Relaxed** uses 1,500 ms and 100 ms. Under Relaxed, ordinary P2C often matched LP.
- The [estimator](../analysis/estimate.py) discards the first 30 seconds for latency, counts failed requests against the percentiles and checks backlog growth. A run with unsent requests fails. The [report](../analysis/fleet_report.py) records the verdict in `slo_pass`.
- In ascending load order, stop at the first rate that fails on any seed. **Strict goodput** is the preceding passing rate. The CSV field `goodput_rps` counts individual requests meeting both limits per second at a particular load. A failing run can still have a high `goodput_rps`.

## Why prompt length matters

The [5060](../results/profiling/20261214t121421z-capacity-rtx5060/capacity.json) and [4090](../results/profiling/20261214t114619z-capacity-rtx4090/capacity.json) profiles measure capacity in requests/s **per GPU**. The last three columns give the percentage of each bucket that the linear program sends to 4090s.

| Input tokens | Representative length | 5060 | 4090 | Capacity ratio | [6/3 plan](../results/fleet/plan_strict_6x5060_3x4090.json) | [4/1 plan](../results/fleet/plan_strict_4x5060_1x4090.json) | [10/1 plan](../results/fleet/plan_strict_10x5060_1x4090.json) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Up to 512 | 256 | 20.61 | 84.16 | 4.08× | 100% | 100% | 0% |
| 513–1,024 | 768 | 7.27 | 26.11 | 3.59× | 0% | 0% | 0% |
| 1,025–2,048 | 1,536 | 3.56 | 14.54 | 4.08× | 52.09% | 19.94% | 0% |
| Above 2,048 | 3,072 | 0.619 | 9.84 | **15.91×** | 100% | 100% | 97.78% |

The 4090 has more relative capacity at 256 tokens than at 768. That explains the nonmonotonic split on 6/3. On 10/1 the lone 4090 serves almost exclusively long prompts and the 5060 pool takes the remaining 2.22% of that bucket. The plan predicts a capacity ceiling. The table above reports what actually passed.

### Long-prompt latency

At **68.48 requests/s on 10/1**, all scheduled requests completed for both policies and all three seeds. Only LP + P2C kept the 3,072-token p95 TTFT under 500 ms on every seed. This check avoids the connection failures in the 6/3 demonstration.

| Policy | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Prefix affinity | 4,005.9 ms | 4,118.6 ms | 6,579.2 ms |
| LP + P2C | 423.7 ms | 477.2 ms | 482.0 ms |

[Source rows](../results/fleet/20261218t231605z-fleet/summary_strict.csv) use `rate=68.48` and `p95ttft_3072` in seconds. The [Validation dashboard](../monitoring/README.md#validation) shows these six values below the rolling replay.

## Speed weighting

S3 compares `lp` with `weighted` on a separate geometric rate grid. It uses random choice within a pool, so its LP rates differ from the LP + P2C results. Both policies ran with three seeds. Speed weighting left some long prompts on 5060s. At the first failing load, at least one seed exceeded the 500 ms TTFT limit for 3,072 tokens in every fleet.

| Fleet | LP (req/s) | Weighted (req/s) | Ratio | First weighted failure (req/s) |
|---|---:|---:|---:|---:|
| [6/3](../results/fleet/20261216t072653z-fleet/summary_strict.csv) | 81.51 | 67.32 | **1.21×** | 74.08 |
| [4/1](../results/fleet/20261215t012728z-fleet/summary_strict.csv) | 36.10 | 18.52 | **1.95×** | 20.37 |
| [10/1](../results/fleet/20261216t232316z-fleet/summary_strict.csv) | 61.71 | 31.65 | **1.95×** | 34.82 |

**The preregistered fallback passed. The original design remains undecided.** Only ten 5060s were available. The team substituted 10/1 for 12/1 before collecting data and did not run 12/3. The 6/3 result cleared the 1.20× threshold by the smallest available grid margin.

## Dynamic routing

| Workload | Observation | Interpretation |
|---|---|---|
| Single turn, three seeds | The dynamic router and LP + P2C both reached 37.96 req/s on [4/1](../results/fleet/20261215t193954z-fleet/summary_strict.csv) and 95.22 on [6/3](../results/fleet/20261218t024105z-fleet/summary_strict.csv). | Cross-pool spillover was rare. The token gate reduced SLO-meeting completions under overload. Neither added capacity. |
| ShareGPT, one seed per fleet | Dynamic routing and LP + P2C passed at 0.8× the modeled ceiling. P2C and prefix affinity reached 0.5× on both [4/1](../results/fleet/20261214t215858z-fleet/summary_strict.csv) and [6/3](../results/fleet/20261219t231547z-fleet/summary_strict.csv). | Tracking prefixes improved cache hits. The router migrated most eligible conversations to a 4090, outside the predicted stay range. |
| ShareGPT, [4/1 follow-up](../results/fleet/20261220t020248z-fleet/summary_strict.csv), three seeds | At 62.12 req/s, eligible turns had median TTFT of 0.63–2.31 s with the stay option and 12.7–14.0 s without it. | Staying helped when the only 4090 queued. Neither policy passed the fleet SLO at that load. |

The cross-node data plane used direct HTTP. Ray Serve integration was tested locally. Multiple routers were simulated. The [policy diagram](figures/dynamic-routing.png) shows the optional decision path.

## GPU slicing

On one RTX 4090, HAMi enforced the memory quota of each of three slices. Combined KV capacity fell from **595,520 to 285,456 tokens**. With both neighbors busy, median TPOT rose **4.04×** without a compute cap and **4.03×** with `gpucores=33`. The cap did not isolate latency in this setup.

| Throughput relative to one whole GPU | Latency with two busy neighbors |
|---|---|
| ![Three uncapped slices retained 77.8% of decode-heavy and 92.9% of prefill-heavy throughput.](figures/hami_p6_throughput.png) | ![Median time per token rose roughly fourfold with and without the compute cap.](figures/hami_p7_tpot.png) |

These are single-run measurements per condition. See [KV allocation](../results/smoke/20261124T065931Z/), [throughput and latency sources](../analysis/hami_figures.py) and [the experiment log](research_log.md). The planned 12-GPU comparison was blocked by hardware availability.

## Reproduce the tables

From the repository root, run the following command with Python 3. It reads committed summaries without decompressing requests, changing result files or contacting a cluster.

```sh
python3 analysis/strict_results.py
```

The first two rates and the L1 ratio correspond to the main comparison. The last two rates and the S3 ratio correspond to speed weighting. For a per-request audit, use a scratch copy of the run directory. Decompress its `r*.csv.gz` files alongside the metadata and run `python3 analysis/fleet_report.py <copy> --hackmd 0.5,0.05`. That command writes `summary.csv` in the copy.

## Run index

The 16 fleet runs below include the exploratory sweeps and follow-ups. Use the three-seed rows for the main comparisons. The [status table](status.md) maps each run to the original plan. The [research log](research_log.md) preserves the decisions made before each run.

| Fleet | Experiment | Seeds | Strict | Relaxed |
|---|---|---:|---|---|
| 4/1 | [Single-turn baseline sweep](../results/fleet/20261214t154953z-fleet/) | 1 | [CSV](../results/fleet/20261214t154953z-fleet/summary_strict.csv) · [Report](../results/fleet/20261214t154953z-fleet/report_strict.txt) | [CSV](../results/fleet/20261214t154953z-fleet/summary_relaxed.csv) |
| 4/1 | [Admission-control rerun](../results/fleet/20261214t192001z-fleet/) | 1 | [CSV](../results/fleet/20261214t192001z-fleet/summary_strict.csv) · [Report](../results/fleet/20261214t192001z-fleet/report_strict.txt) | [CSV](../results/fleet/20261214t192001z-fleet/summary_relaxed.csv) |
| 4/1 | [Dynamic policy pilot](../results/fleet/20261214t204030z-fleet/) | 1 | [CSV](../results/fleet/20261214t204030z-fleet/summary_strict.csv) · [Report](../results/fleet/20261214t204030z-fleet/report_strict.txt) | [CSV](../results/fleet/20261214t204030z-fleet/summary_relaxed.csv) |
| 4/1 | [ShareGPT sessions](../results/fleet/20261214t215858z-fleet/) | 1 | [CSV](../results/fleet/20261214t215858z-fleet/summary_strict.csv) · [Report](../results/fleet/20261214t215858z-fleet/report_strict.txt) | [CSV](../results/fleet/20261214t215858z-fleet/summary_relaxed.csv) |
| 4/1 | [Speed weighting, S3](../results/fleet/20261215t012728z-fleet/) | 3 | [CSV](../results/fleet/20261215t012728z-fleet/summary_strict.csv) · [Report](../results/fleet/20261215t012728z-fleet/report_strict.txt) | [CSV](../results/fleet/20261215t012728z-fleet/summary_relaxed.csv) |
| 4/1 | [LP + P2C and dynamic routing](../results/fleet/20261215t193954z-fleet/) | 3 | [CSV](../results/fleet/20261215t193954z-fleet/summary_strict.csv) · [Report](../results/fleet/20261215t193954z-fleet/report_strict.txt) | [CSV](../results/fleet/20261215t193954z-fleet/summary_relaxed.csv) |
| 6/3 | [Single-turn sweep and Grafana replay](../results/fleet/20261216t040839z-fleet/) | 1 | [CSV](../results/fleet/20261216t040839z-fleet/summary_strict.csv) · [Report](../results/fleet/20261216t040839z-fleet/report_strict.txt) | [CSV](../results/fleet/20261216t040839z-fleet/summary_relaxed.csv) |
| 6/3 | [Speed weighting, S3](../results/fleet/20261216t072653z-fleet/) | 3 | [CSV](../results/fleet/20261216t072653z-fleet/summary_strict.csv) · [Report](../results/fleet/20261216t072653z-fleet/report_strict.txt) | [CSV](../results/fleet/20261216t072653z-fleet/summary_relaxed.csv) |
| 10/1 | [Speed weighting, S3](../results/fleet/20261216t232316z-fleet/) | 3 | [CSV](../results/fleet/20261216t232316z-fleet/summary_strict.csv) · [Report](../results/fleet/20261216t232316z-fleet/report_strict.txt) | [CSV](../results/fleet/20261216t232316z-fleet/summary_relaxed.csv) |
| 10/1 | [Single-turn baseline sweep](../results/fleet/20261217t231603z-fleet/) | 1 | [CSV](../results/fleet/20261217t231603z-fleet/summary_strict.csv) · [Report](../results/fleet/20261217t231603z-fleet/report_strict.txt) | [CSV](../results/fleet/20261217t231603z-fleet/summary_relaxed.csv) |
| 6/3 | [LP + P2C and dynamic routing](../results/fleet/20261218t024105z-fleet/) | 3 | [CSV](../results/fleet/20261218t024105z-fleet/summary_strict.csv) · [Report](../results/fleet/20261218t024105z-fleet/report_strict.txt) | [CSV](../results/fleet/20261218t024105z-fleet/summary_relaxed.csv) |
| 10/1 | [LP + P2C and prefix affinity](../results/fleet/20261218t231605z-fleet/) | 3 | [CSV](../results/fleet/20261218t231605z-fleet/summary_strict.csv) · [Report](../results/fleet/20261218t231605z-fleet/report_strict.txt) | [CSV](../results/fleet/20261218t231605z-fleet/summary_relaxed.csv) |
| 4/1 | [Length-unaware baselines](../results/fleet/20261219t014802z-fleet/) | 3 | [CSV](../results/fleet/20261219t014802z-fleet/summary_strict.csv) · [Report](../results/fleet/20261219t014802z-fleet/report_strict.txt) | [CSV](../results/fleet/20261219t014802z-fleet/summary_relaxed.csv) |
| 6/3 | [Length-unaware baselines](../results/fleet/20261219t041636z-fleet/) | 3 | [CSV](../results/fleet/20261219t041636z-fleet/summary_strict.csv) · [Report](../results/fleet/20261219t041636z-fleet/report_strict.txt) | [CSV](../results/fleet/20261219t041636z-fleet/summary_relaxed.csv) |
| 6/3 | [ShareGPT sessions](../results/fleet/20261219t231547z-fleet/) | 1 | [CSV](../results/fleet/20261219t231547z-fleet/summary_strict.csv) · [Report](../results/fleet/20261219t231547z-fleet/report_strict.txt) | [CSV](../results/fleet/20261219t231547z-fleet/summary_relaxed.csv) |
| 4/1 | [Stay versus migrate, P23-2](../results/fleet/20261220t020248z-fleet/) | 3 | [CSV](../results/fleet/20261220t020248z-fleet/summary_strict.csv) · [Report](../results/fleet/20261220t020248z-fleet/report_strict.txt) | [CSV](../results/fleet/20261220t020248z-fleet/summary_relaxed.csv) |
