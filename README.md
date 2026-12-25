# HeteroServe

How many concurrent requests can a small lab serve on the GPUs it already owns? HeteroServe measures how much traffic each GPU can handle at different prompt lengths, then routes requests across a mixed Kubernetes cluster.

**Six RTX 5060s and three RTX 4090s sustained 95.22 requests/s with length-aware routing, compared with 47.61 for prefix affinity.** Across three GPU configurations, the gain ranged from **1.19× to 2.00×** under the same strict latency targets.

[Watch the 3-minute demo](https://heteroserve-demo.snowyisle512.chatgpt.site/) · [Architecture](#architecture) · [Results](#results) · [Run Grafana](#grafana-demo) · [Experiment records](docs/results.md)

## Architecture

![Single-GPU measurements and the Azure prompt mix feed a linear program. A CPU load pod uses the resulting plan to select a GPU pool and a vLLM replica. The client records streamed responses for SLO checks. Prometheus and Grafana show recorded or private live metrics.](docs/figures/system.png)

[Full-size diagram](docs/figures/system.png) · [Editable draw.io source](docs/figures/heteroserve.drawio) · [Request, deployment and policy details](docs/figures/README.md)

1. **Profile each GPU.** At 768 input tokens, one 4090 handled **3.6×** the load of a 5060 within the latency budget. At 3,072 tokens, the ratio rose to **15.9×**. A single speed weight misses that difference.
2. **Plan offline.** The [linear program](analysis/fleet_plan.py) uses [measured capacity](profiling/capacity.py), prompt frequencies and GPU counts to maximize the arrival rate. It writes a [table of routing probabilities](results/fleet/plan_strict_6x5060_3x4090.json). Recompute it when the hardware or workload changes.
3. **Route online.** The [CPU load pod](profiling/fleet.py) samples a pool by prompt length. Power of two choices (P2C) picks the replica with fewer requests in flight from two random candidates. Each GPU runs a full copy of Qwen2.5-1.5B-Instruct on vLLM 0.29.
4. **Measure at the client.** A single replica streams tokens back over HTTP. The [report](analysis/fleet_report.py) checks latency and backlog by prompt length. Grafana helps explain queue and cache behavior. The static router does not depend on Grafana.

For example, [request 2834](results/fleet/20261216t040839z-fleet/r95.22_lp_p2c.csv.gz) had 3,072 input tokens. The plan sent it to the 4090 pool. Replica 7 returned the first token in **131 ms** and all 64 tokens in **602 ms**.

Cross-node networking blocked Ray Serve on the cluster. The measured path used direct HTTP over the host network. The [local Ray Serve adapter](serving/hetero_router.py) shares the [optional Stage 2 policy](serving/policy.py). Multiple routers were [evaluated in simulation](analysis/multirouter_sim.py).

## Results

A rate passed only if **all four prompt buckets passed on all three seeds**. The p95 limits were **500 ms** to the first token (TTFT) and **50 ms** per output token (TPOT). The backlog also had to remain stable. Rates below are offered requests per second.

![Strict goodput and the effect of GPU mix. Compared with prefix affinity, LP plus P2C sustained 2.00 times the load on 6/3, 1.50 on 4/1 and 1.19 on 10/1.](docs/figures/strict-goodput.svg)

[Three-seed measurements and CSVs](docs/results.md#strict-goodput) · [How to reproduce the comparison](docs/results.md#reproduce-the-tables)

Prefix affinity was the strongest baseline that ignored prompt length. The fleet harness implements Ray's policy using token blocks. With relaxed targets, ordinary P2C often matched LP. The fleet tests covered one model and two GPU types. Only ten 5060s were available, so 10/1 replaced 12/1.

| Follow-up | What the experiments showed |
|---|---|
| [Speed weighting](docs/results.md#speed-weighting) | LP sustained **1.21×–1.95×** the load. Long prompts on 5060s hit the first-token limit first. The preregistered fallback passed. The original hardware plan remains undecided. |
| [Dynamic routing](docs/results.md#dynamic-routing) | Spillover and token gating added no single-turn capacity. Under overload the gate reduced the number of requests meeting both targets per second. Prefix tracking improved cache hits in multi-turn tests. |
| [GPU virtualization](docs/results.md#gpu-slicing) | Splitting one 4090 into three HAMi devices isolated memory capacity. With busy neighbors, median time per token still rose **4.03×** under the compute cap. |

## Grafana demo

[Watch the recorded walkthrough](https://heteroserve-demo.snowyisle512.chatgpt.site/) or run the replay locally with Docker Compose. No GPU, lab network or cluster credentials are required.

```sh
docker compose -f monitoring/compose.yaml up -d
```

Open [Performance](http://127.0.0.1:3300/d/heteroserve-fleet/heteroserve-performance?kiosk&theme=dark), [GPU cluster](http://127.0.0.1:3300/d/heteroserve-gpus/heteroserve-gpu-cluster?kiosk&theme=dark) and [Validation](http://127.0.0.1:3300/d/heteroserve-validation/heteroserve-validation?kiosk&theme=dark). Allow 185 seconds for a full window. The dashboards refresh every five seconds.

![Grafana replay of two measured runs at 95.22 requests per second. The busiest 5060 queue peaked at 115 requests with prefix affinity and two with LP plus P2C.](docs/figures/fleet-replay.png)

The two runs used the same arrival schedule. Prefix affinity had **3,977 connection errors** and gaps in replica telemetry. The [separate 10/1 comparison](docs/results.md#long-prompt-latency) shows a latency gap even when every request completed.

[All three dashboard screenshots](monitoring/README.md#dashboard-gallery) · [Private live monitoring](monitoring/README.md#live-validation) · [Stop the replay](monitoring/README.md#local-replay)

## Repository guide

| Task | Start here |
|---|---|
| Verify a number | [Results and run index](docs/results.md) · [Preregistered decisions](docs/research_log.md) · [Plan status](docs/status.md) |
| Understand the model | [Research overview](docs/overview.md) · [Capacity model](docs/model.md) · [Routing design](docs/router.md) · [Digital twin](docs/twin.md) |
| Reproduce an experiment | [Operations and tests](docs/operations.md) · [Kubernetes templates](k8s/) · [Launchers](scripts/) · [Load generation](profiling/) |
| Inspect the implementation | [Routing policies](serving/) · [Analysis](analysis/) · [Monitoring](monitoring/) |
| Find the original measurements | [Single-GPU runs](results/profiling/) · [Fleet runs](results/fleet/) · [Smoke tests](results/smoke/) |

The [team plan](https://hackmd.io/@vincentCH/rkkw56bpfe) and [experiment log](docs/research_log.md) document changes since the [original proposal](docs/proposal.md). Coordinate shared-cluster runs with the operator. Keep endpoints and credentials private. Run `scripts/check_no_cluster_info.sh` before publishing data.
