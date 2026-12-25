# Grafana for the HeteroServe fleet

[Performance](fleet.json) tracks request rates and queue growth. [GPU cluster](gpus.json) identifies the replicas under pressure. [Validation](validation.json) shows what a client experiences at each prompt length. All three refresh every **five seconds**. The navigation links carry the data source, mode and time range between pages.

[Watch the three-minute replay](https://heteroserve-demo.snowyisle512.chatgpt.site/) · [Dashboard gallery](#dashboard-gallery) · [Full experiment results](../docs/results.md) · [Live validation](#live-validation)

## Local replay

Run from the repository root. Docker Compose exposes only Grafana on loopback. The anonymous viewer can read the recorded data. Keep this stack separate from production.

```sh
docker compose -f monitoring/compose.yaml up -d
docker compose -f monitoring/compose.yaml ps
```

Open [Performance](http://127.0.0.1:3300/d/heteroserve-fleet/heteroserve-performance?kiosk&theme=dark), [GPU cluster](http://127.0.0.1:3300/d/heteroserve-gpus/heteroserve-gpu-cluster?kiosk&theme=dark) or [Validation](http://127.0.0.1:3300/d/heteroserve-validation/heteroserve-validation?kiosk&theme=dark). Select **Recorded fleet** and **Replay**. Start at least 185 seconds before the demo to fill the window. Use a relative time range ending at **now** to follow incoming samples.

**UP** means every configured target answered its last scrape. **DOWN** means at least one scrape failed. **N/A** means there is no target series for that job. Check **Replicas reporting** separately. A healthy replay endpoint can deliver an incomplete recording. Historical peaks stay visible until they leave the selected range. Switching the local demo to **Live** leaves the measurement panels empty.

Restart the loop with `docker compose -f monitoring/compose.yaml restart replay`. Previous samples remain until they leave the selected window. Check the recordings with `python3 monitoring/test_replay.py`. Stop the stack with `docker compose -f monitoring/compose.yaml down`. Add `-v` only to discard its local volumes.

## Dashboard gallery

These screenshots show one aligned replay window in the local Grafana instance. The clock shows replay time. Each policy ran separately on the same six RTX 5060s and three RTX 4090s. The recorded target rate was 95.22 requests/s. The top cards show the last 30 seconds, so their values can differ from the full-run table below.

### Performance

![Grafana Performance with the same dispatch rate for both policies. The peak queue on one RTX 5060 was 115 for prefix affinity and 2 for LP plus P2C.](../docs/figures/fleet-replay.png)

Start with the matched dispatch rates, then compare successful completions and the number meeting both latency limits. The queue peaks use the full visible range. Coverage dropped during the prefix run even though the replay endpoint was healthy.

### GPU cluster

![Per-replica KV cache timeline and current waiting, running and preemption measurements. Six RTX 5060s show repeated high occupancy and missing samples under prefix affinity.](../docs/figures/fleet-gpus.png)

Compare the two rows for each replica. IDs 0–5 are RTX 5060s and 6–8 are RTX 4090s. Red means at least 90% of the vLLM KV cache is occupied. Blank intervals have no sample. The bars below show reporting replicas at the end of the selected window. Physical GPU utilization, power and VRAM require a separate live exporter.

### Validation

![Rolling 6/3 client latency and routing share for 3,072-token prompts above a fixed three-seed 10/1 comparison.](../docs/figures/fleet-validation.png)

The top row follows the selected prompt length. LP sent every 3,072-token prompt in this 6/3 run to a 4090. The bottom row is a separate, fixed **10/1** benchmark at **68.48 requests/s**. All requests completed in those six runs.

### Three-minute walkthrough

| Time | Show | What to check |
|---|---|---|
| 0:00–0:35 | Performance | Two separate runs used the same GPU counts, arrival schedule and token lengths. Each offered 95.22 requests/s to six 5060s and three 4090s. Compare dispatched, completed and SLO-meeting rates. |
| 0:35–1:10 | Select RTX 5060 | Compare peak queues and KV cache use. The peak on one 5060 fell from 115 to 2. Check reporting coverage. The GPU selector filters the four pool trends. The top rates cover the fleet. |
| 1:10–1:45 | GPUs | Compare each pair of rows in the KV timeline. Red means at least 90% occupancy. Blank spans mean missing samples. The 4090s took more of the work under LP + P2C. |
| 1:45–2:25 | Validation, 3,072 tokens | Check the share sent to 4090s, then compare client p95 against the 500 ms first-token and 50 ms per-token lines. Switch to 768 tokens to see the routing decision change. |
| 2:25–3:00 | Replay-only 10/1 comparison | All requests completed here. At 68.48 requests/s, only LP + P2C kept the longest bucket below 500 ms on all three seeds. Finish with the [full Strict capacity results](../README.md#results). |

### How to interpret the data

| Recorded 6/3 run | Dispatched | Completed successfully | Largest 5060 queue | Peak 5060 KV | SLO met/s | Strict |
|---|---:|---:|---:|---:|---:|---|
| Prefix affinity | 17,135 | 13,158 | 115 | 100% | 31.67 | Fail |
| LP + P2C | 17,135 | 17,135 | 2 | 57.84% | 94.62 | Pass |

These are [whole-run results](../results/fleet/20261216t040839z-fleet/summary_strict.csv). The [prefix log](../results/fleet/20261216t040839z-fleet/r95.22_prefix.csv.gz) contains **3,977 connection errors**. The [LP log](../results/fleet/20261216t040839z-fleet/r95.22_lp_p2c.csv.gz) has none. The runs used different prompt contents to avoid cross-run cache reuse. Queue and cache observations alone cannot explain the entire performance gap.

The separate [10/1 Strict report](../results/fleet/20261218t231605z-fleet/summary_strict.csv) controls for this failure mode. At the same offered rate of **68.48 requests/s** on both policies, the 3,072-token p95 first-token times were **4.006, 4.119 and 6.579 s** for prefix affinity and **424, 477 and 482 ms** for LP + P2C. This fixed comparison is available only in Replay and stays on the 3,072-token bucket.

- The [replay service](replay.py) aligns the [prefix](../results/fleet/20261216t040839z-fleet/r95.22_prefix_metrics.csv) and [LP](../results/fleet/20261216t040839z-fleet/r95.22_lp_p2c_metrics.csv) samples by elapsed time. It replays the 180-second load window at the original pace, omits the drain and leaves a five-second gap. The x-axis uses local replay time. Prometheus samples the vLLM feed every second and the client feed every two seconds.
- Under prefix affinity, **192 of 540** expected 5060 samples were blank. A missing observation leaves a gap. Sums and peaks include only reporting replicas. Preemptions/s is a 30-second counter-rate estimate. The replay rebases each replica's counter at the start of each loop. A scrape can miss a brief peak.
- The [client metrics](../profiling/fleet_metrics.py) use the trailing 30 seconds, or elapsed time during startup. Dispatch counts include failed connections and exclude requests still waiting at the gate or rejected before dispatch. Completion rates and p95 use successful responses. Replay reconstructs completion time from request start plus end-to-end latency. Live TTFT includes time spent at the routing gate.
- **SLO met/s** counts successful completions meeting both latency limits per second. The [Strict report](../analysis/fleet_report.py) evaluates the run after 30 seconds of warm-up, includes failures, checks backlog stability and requires every bucket to pass. Use the three-seed report for capacity claims.

## Live validation

Use private Prometheus and authenticated Grafana during an approved window. An existing vLLM workload is enough for the server panels. The client and hardware feeds are optional. Keep real targets in the ignored local file `monitoring/live-scrape.yml` or in the operator's private configuration. The committed example contains placeholders only.

1. **Confirm the inventory.** Check the GPU type and backend index for each active replica with the operator. Verify reachability from the private monitoring network. Reuse existing jobs where possible. The [example configuration](live-scrape.example.yml) uses reserved placeholder names. Merge only applicable jobs and replace targets privately. Use one fleet per job set.
2. **Connect the sources below.** Validate the complete configuration with `promtool check config` before the owner reloads it. The example uses five-second scrapes with a three-second timeout. With five-second Grafana refreshes, a new event can take roughly ten seconds to appear. Server percentiles and completion rates need at least two scrapes.
3. **Import all three JSON files** into a private Grafana folder. Keep their UIDs for navigation. Check for existing dashboards before importing. If a UID changes, update the links in the other dashboards. Select the private Prometheus source and **Live · private fleet**. Start with the last 15 minutes. Expand **Live only** on the GPU page.
4. **Check coverage** with the queries below. Compare target and reporting counts with the approved inventory. Each replica should emit one running, waiting and KV series. Resolve extra engine dimensions, duplicated targets or missing labels before interpreting totals.
5. **Report aggregate results** for the approved window, including GPU counts, coverage and any gaps. Keep addresses, node names, UUIDs, credentials and raw logs private. Have the monitoring owner remove temporary jobs when the pods exit.

| Job | Source and scope |
|---|---|
| `heteroserve-live` | One vLLM `/metrics` target per replica on the [fleet launcher's](../scripts/fleet_compare.sh) port 18000. Label each with a unique numeric `backend`, `gpu=rtx5060` or `rtx4090`, and `policy=fleet`. Server metrics alone cannot identify the active routing policy. The one-minute server histograms exclude client and router delays. |
| `heteroserve-live-client` | One active [load process](../profiling/fleet.py) on port 9408. It exports per-policy rolling rates, client p95 and the share sent to 4090s. The endpoint is disabled by default. No client job means these panels have no data. |
| `heteroserve-live-gpu` | NVIDIA GPU exporter with `nvidia_smi_*` metrics. Match the same backend and GPU labels as vLLM. The example assumes exactly one physical card per target. For shared exporters, filter and map devices by UUID privately before dropping identifying labels. A NodePort address alone cannot identify a physical GPU. |

For the next authorized load run, set `FLEET_METRICS_HOST` to the private IPv4 address of the **load generator node** before starting `scripts/fleet_compare.sh`. Direct users of `profiling/fleet.py` can add `--metrics-host "$FLEET_METRICS_HOST"`. The host-networked process binds only that address. Restrict port 9408 to the approved scraper because the endpoint has no authentication. It closes between runs, so **DOWN** can be expected during pauses. Never expose the endpoint publicly.

```promql
count by (job, gpu) (up{job=~"heteroserve-live(-client|-gpu)?"})
sum by (job, gpu) (up{job=~"heteroserve-live(-client|-gpu)?"})
count by (gpu) (vllm:num_requests_running{job="heteroserve-live"})
count by (gpu) (vllm:num_requests_waiting{job="heteroserve-live"})
count by (gpu) (vllm:kv_cache_usage_perc{job="heteroserve-live"})
count by (gpu, backend) (nvidia_smi_power_draw_watts{job="heteroserve-live-gpu"})
```

An idle replica can report zero. Missing series should stay blank. Check the selected mode, time range, scrape status, metric names and labels if a panel has no samples. The 6/3 recording has no synchronized GPU power, VRAM or utilization data. Those panels require the live exporter.
