# HeteroServe

How much concurrent LLM traffic can a small lab or company serve on the GPUs it already owns? HeteroServe measures how many requests each GPU can handle at each prompt length, then uses those measurements to route requests across a mixed Kubernetes cluster.

**On six RTX 5060s and three RTX 4090s, length-aware routing sustained 95.22 requests/s under the strict latency target. Prefix affinity sustained 47.61.** The advantage varied from **1.19× to 2.00×** across the three fleets.

[Architecture](#architecture) · [Run the Grafana demo](#grafana-demo) · [Three-seed results](#results) · [Experiment index](docs/status.md) · [Operations](docs/operations.md)

## Architecture

![Offline GPU profiling and workload mix produce an LP plan. The load pod chooses a GPU pool and replica, records streamed latencies, and keeps client-side SLO reports separate from vLLM telemetry in Grafana.](docs/figures/system.png)

[Edit all four diagrams in draw.io](docs/figures/heteroserve.drawio) · [Figure sources](docs/figures/README.md)

### 1. Decide how to split the workload

A 4090 can handle about four times as many short prompts as a 5060 under the same latency target. At 3,072 tokens the ratio reaches **15.9×**. A single speed weight misses that difference. Even a simple length cutoff misses the advantage on short prompts.

[Single-GPU profiling](profiling/capacity.py) measures the highest stable arrival rate for each GPU type and prompt bucket. The [LP planner](analysis/fleet_plan.py) combines these rates with the Azure conversation length mix and the available GPU counts. It maximizes the offered rate subject to each pool's capacity. Its output is a probability table and a modeled upper bound.

| Input tokens | Representative prompt | 5060 capacity | 4090 capacity | Share sent to 4090s on 6/3 |
|---|---:|---:|---:|---:|
| Up to 512 | 256 | 20.6 req/s | 84.2 req/s | 100% |
| 513–1,024 | 768 | 7.27 req/s | 26.1 req/s | 0% |
| 1,025–2,048 | 1,536 | 3.56 req/s | 14.5 req/s | 52.09% |
| Above 2,048 | 3,072 | 0.619 req/s | 9.84 req/s | 100% |

These are per-GPU capacities. The final column comes from the [6/3 Strict plan](results/fleet/plan_strict_6x5060_3x4090.json). A different fleet or workload needs its own plan.

### 2. Route one request

![Request 2834 enters the 3,072-token bucket, goes to the 4090 pool, runs on replica 7 and streams its first token in 131 ms.](docs/figures/architecture.png)

The router loads the plan once. For each request it samples a GPU type from the bucket's row. Within that pool, **power of two choices (P2C)** samples two distinct replicas and chooses the one with fewer requests in flight. Ties are random. A one-replica pool has no second choice.

In the [recorded request log](results/fleet/20261216t040839z-fleet/r95.22_lp_p2c.csv.gz), request `2834` went to replica `7`. The first token arrived in **131 ms** and all 64 output tokens arrived in **0.602 s**. This is one request from the demo run.

### 3. Run across Kubernetes nodes

![One CPU load pod sends each request to a single vLLM pod in one of two GPU pools. Stream completion releases the local in-flight count and writes a latency record.](docs/figures/deployment.png)

- [The fleet launcher](scripts/fleet_compare.sh) creates one vLLM pod per GPU and a CPU load pod on a separate node. Each replica serves the full Qwen2.5-1.5B-Instruct model. Requests run independently across replicas.
- [The load generator and router](profiling/fleet.py) share one process. The router increments a local counter, sends one streaming `POST /v1/completions` over the host network, and decrements the counter on completion or error. [The streaming client](profiling/sweep.py) measures latency.
- The cluster's cross-node networking blocked the Ray Serve deployment. The measured path used direct HTTP. The [Ray Serve adapter](serving/hetero_router.py) was tested locally and shares the [Stage 2 policy](serving/policy.py). Multi-router coordination was [simulated](analysis/multirouter_sim.py).

### 4. Test whether dynamic routing helps

![The optional Stage 2 router checks cache locality, conditional spillover and token budgets. A request that cannot fit waits in its pool's FIFO queue and retries on completion.](docs/figures/dynamic-routing.png)

Only the optional `hetero` policy uses vLLM telemetry for routing. The static LP + P2C path uses local in-flight counts. Grafana observes the fleet independently.

| Decision | What the Stage 2 router checks |
|---|---|
| Stay with a cached conversation | Compare queue time plus uncached prefill cost against migration. Require room for the new tokens and KV use below 75%. |
| Switch pools | Source utilization above 80% and target below 40%. A waiting 4090 pool can also trigger backfill to a 5060 with enough KV space. Check the optional deadline. |
| Choose a replica | Filter by token budget and KV headroom. Compare two candidates using uncached prefill work and active requests. A cached prefix can nominate one candidate. |
| Wait and retry | Keep the original pool choice. Queue in arrival order per pool, retry when capacity frees up and count the wait in client latency. |

**Outcome.** On single-turn traffic, Stage 2 matched LP + P2C. Spill was rare and the gate reduced SLO-meeting requests per second under overload. Prefix tracking improved cache hits in multi-turn ShareGPT tests. Staying on the original replica helped when the single 4090 queued on 4/1.

## Grafana demo

Run from the repository root with Docker Compose. The demo needs no GPUs, cluster credentials or traffic to the lab.

```sh
docker compose -f monitoring/compose.yaml up -d
```

Open [Performance](http://127.0.0.1:3300/d/heteroserve-fleet/heteroserve-performance?kiosk&theme=dark) → [GPU cluster](http://127.0.0.1:3300/d/heteroserve-gpus/heteroserve-gpu-cluster?kiosk&theme=dark) → [Validation](http://127.0.0.1:3300/d/heteroserve-validation/heteroserve-validation?kiosk&theme=dark). All three dashboards refresh every five seconds. **Replay** aligns two measured 6/3 runs at 95.22 requests/s. The local demo has no connection to production.

The largest observed queue on a single 5060 reached **115 requests with prefix affinity and 2 with LP + P2C**. Check reporting coverage alongside the queue. Prefix affinity also had connection failures. Validation includes a separate 10/1 comparison where every request completed across all three seeds.

[Three-minute walkthrough](monitoring/README.md#three-minute-walkthrough) · [Connect a private live fleet](monitoring/README.md#live-validation) · [Recorded measurements](results/fleet/20261216t040839z-fleet/summary_strict.csv)

To remove the local demo and its disposable data, run

```sh
docker compose -f monitoring/compose.yaml down -v
```

## Results

**Strict goodput** is the highest tested offered rate at which every length bucket passes on all three seeds. Each run must send all scheduled requests. Each bucket needs a stable backlog, p95 time to first token (TTFT) ≤ **500 ms** and p95 time per output token (TPOT) ≤ **50 ms**. The CSV field `goodput_rps` counts individual requests meeting the latency targets per second at a given load.

| RTX 5060 / RTX 4090 | LP + P2C | Best length-unaware policy, prefix affinity | Ratio | Load-grid bounds |
|---|---:|---:|---:|---:|
| 6 / 3 | [95.22](results/fleet/20261218t024105z-fleet/summary_strict.csv) | [47.61](results/fleet/20261219t041636z-fleet/summary_strict.csv) | **2.00×** | 1.82–2.20 |
| 4 / 1 | [37.96](results/fleet/20261215t193954z-fleet/summary_strict.csv) | [25.31](results/fleet/20261219t014802z-fleet/summary_strict.csv) | **1.50×** | 1.38–1.67 |
| 10 / 1 | [68.48](results/fleet/20261218t231605z-fleet/summary_strict.csv) | [57.67](results/fleet/20261218t231605z-fleet/summary_strict.csv) | **1.19×** | 1.12–1.25 |

Rates are requests/s. The bounds reflect spacing between tested loads. The baseline implements Ray's prefix-affinity policy in the fleet harness. With relaxed latency limits, ordinary P2C often matched LP.

- **Speed weighting (S3).** LP reached 1.95× on 4/1, 1.21× on 6/3 and 1.95× on 10/1. All cleared the 1.2× threshold under the preregistered fallback. Only ten 5060s were available, so 10/1 replaced 12/1. The original S3 verdict remains undecided. We did not run 12/3.
- **GPU virtualization.** Slicing one 4090 into three HAMi devices isolated memory capacity. Total KV capacity fell 52% and a busy neighbor still raised median TPOT by 4×. See [throughput](docs/figures/hami_p6_throughput.png) and [latency](docs/figures/hami_p7_tpot.png).
- **Scope.** One model, two GPU types, an Azure-derived single-turn workload and ShareGPT multi-turn length sequences. The reported ratios apply to the tested Strict workload.

## Repository guide

| Task | Start here |
|---|---|
| Check a claim against the research plan | [Status and run IDs](docs/status.md) · [Research log](docs/research_log.md) · [Eleven findings](docs/overview.md) |
| Inspect the model or a run | [LP model and predictions](docs/model.md) · [Profiling data](results/profiling/) · [Fleet runs](results/fleet/) · [Report code](analysis/fleet_report.py) |
| Reproduce the experiments | [Operations and file reference](docs/operations.md) · [Kubernetes templates](k8s/) · [Launchers](scripts/) · [Load generation](profiling/) |
| Inspect extensions | [Routing policies](serving/) · [Routing theory](docs/router.md) · [Digital twin](docs/twin.md) · [Analysis and simulations](analysis/) |
| Monitor an approved run | [Grafana runbook](monitoring/README.md#live-validation) · [Private scrape example](monitoring/live-scrape.example.yml) |

The [team HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe) defines the project goals. The [November mirror](research/survey_vincentCH.md) predates the December plan. [Status](docs/status.md) tracks that plan and supersedes the [original proposal](docs/proposal.md) and [earlier throughput model](docs/model_v2_nu.md) where they differ.

The production cluster is shared. Arrange an approved window before running cluster scripts. Keep endpoint details and credentials private and run `scripts/check_no_cluster_info.sh` on any data intended for publication.
