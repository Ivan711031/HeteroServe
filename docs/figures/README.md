# HeteroServe architecture figures

The first page of [heteroserve.drawio](heteroserve.drawio) is the [complete system diagram](system.png). Blue arrows show planning and request routing. Green marks the streaming response and the private monitoring feed. Dashed lines carry the plan, logs and metrics. The example uses the [6/3 plan](../../results/fleet/plan_strict_6x5060_3x4090.json).

Open the source in diagrams.net. The other three pages expand individual decisions. Export an edited page as a PNG with a white background.

| Detail | What to follow |
|---|---|
| [Request 2834](architecture.png) | A 3,072-token prompt goes to replica 7 and receives its first token in 131 ms. |
| [Kubernetes deployment](deployment.png) | The CPU load pod selects a single vLLM pod on another node and records the streamed response. |
| [Dynamic routing](dynamic-routing.png) | The optional Stage 2 policy checks cache locality, spillover and token budgets before dispatch. |

See the [Grafana gallery](../../monitoring/README.md#dashboard-gallery) for the recorded dashboards and the [experiment tables](../results.md) for the data behind the [Strict goodput chart](strict-goodput.svg).

The diagrams use [vLLM](https://github.com/vllm-project/media-kit/blob/main/vLLM-Logo.svg), [Kubernetes](https://github.com/kubernetes/kubernetes/blob/master/logo/logo.svg), [Prometheus](https://github.com/prometheus/prometheus/blob/main/documentation/images/prometheus-logo.svg) and [Grafana](https://github.com/grafana/grafana/blob/main/public/img/grafana_icon.svg) project marks. Line icons come from [Lucide](https://lucide.dev/) under the [Lucide and Feather licenses](Lucide-LICENSE.txt).

The [run metadata](../../results/fleet/20261216t040839z-fleet/r95.22_lp_p2c_meta.json) identifies the GPU pools. The [request log](../../results/fleet/20261216t040839z-fleet/r95.22_lp_p2c.csv.gz) supplies the recorded backend and timings. The Prometheus and Grafana path is an optional observer added after the experiments.
