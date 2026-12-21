# Grafana for the HeteroServe fleet

The demo replays two vLLM runs recorded on 16 December 2026. [Live validation](#live-validation) uses an authenticated Grafana installation and a private Prometheus server. Selecting **Live** in the local demo should leave both peak panels and all four charts empty.

![Grafana replay of two measured runs. The longest prefix-affinity queue grows beyond 100, KV fills on the 5060s, and the number of reporting replicas fluctuates.](../docs/figures/fleet-replay.png)

## Local replay

From the repository root, start a disposable stack with Docker Compose. Only Grafana publishes a host port, on loopback. It grants anonymous viewer access to the recorded data. Keep this stack local and separate from production data sources.

```sh
docker compose -f monitoring/compose.yaml up -d
docker compose -f monitoring/compose.yaml ps
```

Open [presentation mode](http://127.0.0.1:3300/d/heteroserve-fleet/heteroserve-vllm-fleet?kiosk&theme=dark) or [the standard dashboard](http://127.0.0.1:3300/d/heteroserve-fleet/heteroserve-vllm-fleet). Select **Recorded fleet** and **Replay**. Start the stack at least 185 seconds before presenting to fill the window with one complete loop.

The two top panels show each pool's highest observed queue on a single replica over the selected time range. **Charts** filters the four trends by GPU type and keeps both peaks visible for comparison. Solid lines represent 5060s and dashed lines represent 4090s. Hover over a chart to align the timestamps across panels.

To restart the recording with Grafana open, run `docker compose -f monitoring/compose.yaml restart replay`. Previous samples remain visible until they leave the time window.

### Three-minute walkthrough

| Time | Show | What to check |
|---|---|---|
| 0:00–0:30 | Source and fleet | Two separate runs, each with six 5060s, three 4090s and 95.22 offered requests/s. Keep the Replay label visible. |
| 0:30–1:15 | Set Charts to RTX 5060 | Follow the orange Prefix curve. The queue builds as the KV cache fills. The peak falls from 115 to 2 waiting requests with LP + P2C. |
| 1:15–2:00 | Set Charts to RTX 4090 | Compare the running requests. LP + P2C puts more work on the 4090s. Their peak queue rises from 0 to 9. |
| 2:00–2:35 | Return to All | Compare running requests with reporting replicas. A drop in coverage can also pull the running total down. |
| 2:35–3:00 | [Client results at 95.22](../results/fleet/20261216t040839z-fleet/summary_strict.csv) and [three-seed results](../README.md#results) | Compare the single-run outcomes below. Then show the separate capacity test across three seeds. |

| One run per policy | Largest 5060 queue | Highest 5060 KV use | SLO-meeting requests/s | All buckets pass Strict |
|---|---:|---:|---:|---|
| Prefix affinity | 115 | 100% | 31.67 | No |
| LP + P2C | 2 | 57.84% | 94.62 | Yes |

The table uses the recorded files. Prometheus may miss a brief peak between scrapes. Streaming client measurements determine the SLO verdict. A queue graph alone cannot establish per-length p95 latency or maximum sustainable load.

### Where the points come from

- The [prefix CSV](../results/fleet/20261216t040839z-fleet/r95.22_prefix_metrics.csv) and [LP + P2C CSV](../results/fleet/20261216t040839z-fleet/r95.22_lp_p2c_metrics.csv) contain samples roughly every two seconds. The matching [prefix metadata](../results/fleet/20261216t040839z-fleet/r95.22_prefix_meta.json) and [LP metadata](../results/fleet/20261216t040839z-fleet/r95.22_lp_p2c_meta.json) supply each start time and backend map.
- [The replay service](replay.py) aligns each sample by `t - t0_epoch`. It exposes the latest recorded gauges at the original pace for the 180-second load window, omits the drain period and leaves five seconds blank between loops. The x-axis shows local replay time.
- A blank sample removes that replica's gauges until its next valid sample. **192 of 540** 5060 samples were blank under prefix affinity. Interpret sums and maxima as observations of reporting replicas. The reporting panel counts running-request series, assuming one series per replica. Complete absence appears as a gap.
- Prometheus reads the replay service once per second. Grafana refreshes every five seconds. The replay omits cumulative counters because the loop would introduce artificial resets.

Run `python3 monitoring/test_replay.py` to check the original traces without Docker. If the dashboard is empty, check `docker compose -f monitoring/compose.yaml logs --tail 20` and confirm the selected source and time range. Restart Grafana after editing the mounted dashboard JSON.

Remove the local demo containers and their disposable storage when finished.

```sh
docker compose -f monitoring/compose.yaml down -v
```

## Live validation

Use an approved window and existing fleet pods in the `heteroserve` namespace. The validation can observe an already scheduled workload. It does not require a new benchmark, a public service, a new operator or a cluster-wide permission change.

1. **Check reachability privately.** From the approved monitoring network, verify that the fleet's vLLM endpoints expose `/metrics`. [The fleet launcher](../scripts/fleet_compare.sh) uses host networking and port `18000`. Confirm the current pod-to-GPU mapping with the operator. Stop if the endpoints are unreachable or the pods have exited.
2. **Use the existing private Prometheus server.** If a compatible job exists, reuse it. Otherwise have its owner merge only the job from [live-scrape.example.yml](live-scrape.example.yml) into their private configuration. Replace the reserved example targets privately, one per replica. Scope the job to this fleet, with `job="heteroserve-live"`, `gpu="rtx5060"` or `gpu="rtx4090"`, and `policy="fleet"`. The policy tag identifies the monitored fleet. It cannot infer which routing policy is active. Check the full configuration with `promtool check config` before the operator reloads it.
3. **Check each target.** After two 15-second scrapes, run the queries below in the private Prometheus UI. Confirm that the target count and reporting count match the approved inventory by GPU type. Every target must be up. Each instance should expose one series per gauge. Resolve duplicate scrapes or extra engine dimensions before using the dashboard totals.
4. **Import [fleet.json](fleet.json)** into a private Grafana folder. Use a fresh UID if that dashboard already exists. Select the approved Prometheus data source and **Live · private fleet**. Use a 15-minute window for live inspection. Keep the local anonymous demo detached from this data source.
5. **Verify and report.** During normal traffic, check queue depth, KV utilization, active requests and reporting coverage for each pool. Idle targets can legitimately report zero. Report only the approved time window, GPU counts, coverage and aggregate observations. Keep hostnames, addresses, instance labels, tokens, raw logs and screenshots containing infrastructure details private.
6. **Clean up.** Ask the monitoring owner to remove any temporary job when the fleet pods stop and revalidate the configuration. Remove only the temporary dashboard if requested. Leave shared services and namespaces in place.

```promql
count by (gpu) (up{job="heteroserve-live"})
sum by (gpu) (up{job="heteroserve-live"})
count by (gpu) (vllm:num_requests_running{job="heteroserve-live"})
count by (gpu) (vllm:num_requests_waiting{job="heteroserve-live"})
count by (gpu) (vllm:kv_cache_usage_perc{job="heteroserve-live"})
```

If the panels are empty, check the selected job, target health, metric names and GPU labels. Keep missing data visible. If live access is unavailable, use the clearly labeled recorded demo.
