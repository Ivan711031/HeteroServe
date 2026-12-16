# HeteroServe Literature Survey

> **Historical (2026-11-20)**: written for the first proposal (calibrated SLO-violation probability); the project then followed the HackMD plan (`docs/status.md`). Still useful as a reference list. Kept for the record; the body is unchanged.

Survey date: 2026-11-20
Scope: SLO-aware LLM inference scheduling, heterogeneous GPU serving, multi-replica routing and latency prediction, tail latency / risk estimation, engineering implementation topics (Ray Serve, vLLM, HAMi, Blackwell).

> **Note on reliability**: This document is compiled mainly from paper abstracts, arXiv pages, and search snippets; **for most papers the full text was not read**. The performance numbers in the tables are all self-reported by the authors, with different baselines and workloads, and cannot be compared directly with each other. Items marked ✅ are ones whose abstract or original front page was actually read; for the rest, read the original again before citing.

---

## 0. Key conclusions (read this section first)

1. **The direction "heterogeneous GPUs + latency prediction + routing" has already been taken by others**, in new 2026 papers, and the proposal's related work must address them head-on:
   - **Lodestar** (arXiv 2606.00946, 2026/05) ✅: an online-learning LLM router that predicts the reward (e.g. TTFT) of each (request, instance) pair, **explicitly supports and evaluates heterogeneous accelerators**, and reports up to 4.38× lower TTFT on heterogeneous clusters.
   - **GoodServe** (arXiv 2605.16867, 2026/05): deadline-oriented, globally coordinated SLO-adaptive routing on heterogeneous resources; it argues for "sending requests with loose SLOs to weak GPUs and reserving strong GPUs for strict requests".
   - **AIBrix v0.4.0 SLO routing**: an open-source, already shipped feature targeting heterogeneous GPU clusters, which routes based on profiling results with policies such as `slo-pack-load` / `slo-least-load`.
   - **QUARTZ** (ACL Findings 2026) ✅: predicts **quantiles** of service time (not a point estimate) and uses them for TTFT-SLO-oriented routing and queueing.
2. Therefore HeteroServe's novelty **cannot be only** "GPU-aware + token-weighted queue + SLO routing". More defensible points of difference:
   - **Calibrated SLO violation probability**: QUARTZ does quantiles and Lodestar does reward prediction, but so far we have not found a routing paper that "estimates the violation probability of each request and validates its calibration quality (reliability diagram / ECE)".
   - **Consumer GPUs with a 3× VRAM gap (8 GB vs 24 GB)**: the bottleneck on the 5060 is likely KV Cache capacity rather than compute, which differs from the A10/L20/A100/H100 combinations used in existing papers. The capacity limit ($M_g$) will dominate queueing behavior; this is a concrete, measurable difference in setting.
   - **Modeling the two queueing layers separately** (Ray Serve router layer vs vLLM engine layer).
   - **Implementation on real Ray Serve**, with Ray's existing P2C / PrefixCacheAffinityRouter as baselines.
3. **The baselines need strengthening**: besides P2C, add at least the idea of AIBrix's SLO routing (profiling-based), Llumnix-style load balancing, and (if it is open source) Lodestar.
4. **Engineering risks confirmed**: the community has reported that the official vLLM image has produced `no kernel image` errors on the RTX 50 series (sm_120), so we need to build our own image or find one that supports sm_120; the interaction between HAMi and vLLM's `gpu_memory_utilization` also has no official documentation.

---

## 1. SLO-aware scheduling (mainly single-cluster / homogeneous)

| System | Source | Core idea | Relation to HeteroServe |
|---|---|---|---|
| **DistServe** | OSDI '24 | Disaggregates prefill / decode onto different instances, targeting goodput (throughput that meets the TTFT+TPOT SLO) | Proposed the goodput metric, which this project adopts |
| **Splitwise** | ISCA '24 | Likewise disaggregates prefill / decode, and places the two phases on different hardware | An early argument that "different phases suit different GPUs" |
| **Llumnix** | OSDI '24 | Runtime request migration between vLLM instances, handling isolation, fragmentation, and priorities | Dynamic load-balancing baseline |
| **QLM** | arXiv 2407.00047 | SLO-oriented queue management using virtual queues and request groups; the authors report +40–90% SLO attainment | Closest in its "queue management" angle; mentions heterogeneous GPUs |
| **Aladdin** | arXiv 2405.06856 | Joint request placement and resource scaling under SLO constraints | Leans toward capacity planning |
| **SLOs-Serve** | arXiv 2504.08784 | Multi-SLO serving; uses the maximum load per GPU at 90% SLO attainment as the capacity metric | Its capacity-metric definition can serve as a reference |
| **SLO-Aware Scheduling for LLM Inferences** | arXiv 2504.14966 | Decides request priority order with simulated annealing; reports up to 5× higher SLO attainment than vLLM | Ordering inside the engine, not cross-replica routing |
| **SCORPIO** | arXiv 2505.23022 | Heterogeneous SLOs (different SLOs for different requests); TTFT Guard + TPOT Guard, credit-based batching | Its experimental design with mixed SLO tiers can serve as a reference |
| **TaiChi** | arXiv 2508.01989 | Unifies prefill-decode aggregation and disaggregation, optimizing for goodput | Background |
| **Andes** | arXiv 2404.16283 | Defines the quality of service of streaming text in terms of user experience (QoE) | Another definition of the TPOT/QoE metric (not directly verified in this search) |

## 2. LLM serving on heterogeneous GPUs

| System | Source | Core idea | Relation to HeteroServe |
|---|---|---|---|
| **Mélange** | arXiv 2404.14527 | Uses ILP to choose the cheapest combination of GPU models; the authors report up to 77% cost savings | A "provisioning" problem, not real-time routing; its analysis that "different request lengths suit different GPUs" can be borrowed |
| **Helix** | arXiv 2406.01566 (CMU) | Formulates serving on heterogeneous GPUs as max-flow / MILP, jointly deciding model placement and request scheduling | Leans toward offline optimization + model partitioning |
| **HexGen / HexGen-2** | arXiv 2311.11514 / 2502.07903 | Asymmetric tensor/pipeline parallelism; HexGen-2 adds prefill/decode disaggregation | Targets partitioning large models across multiple heterogeneous GPUs; in this project each GPU holds a full copy of the model, so the problem is different |
| **ThunderServe** | MLSys '25 (arXiv 2502.09334) | Two-level scheduling on heterogeneous cloud GPUs, assigning GPUs to prefill / decode | Background |
| **Demystifying Cost-Efficiency over Heterogeneous GPUs** | ICML '25 (arXiv 2502.00722) | Measures the cost-efficiency of different GPU combinations | Can support the motivation that "heterogeneous clusters are common and worth studying" |
| **GoodServe** | arXiv 2605.16867 | Deadline-oriented, globally coordinated routing on heterogeneous resources; in a 4-GPU test, oracle goodput 7.51 vs least-request 4.75 | **Direct competitor**; needs a full read for comparison |
| **AIBrix heterogeneous GPU / SLO routing** | AIBrix docs (v0.4.0, experimental) | SLO routing based on profiling: `slo-pack-load`, `slo-least-load`, `slo-least-load-pulling`; tested with A10 + L20 | **An open-source baseline we can compare against**, and it is also vLLM on K8s |

> Observation: existing heterogeneous GPU research mostly uses datacenter GPUs (A10, L20, A100, H100), and mostly deals with "how to partition a large model" or "which GPUs to buy". The setting of **a full small model on every GPU, a large VRAM gap between consumer GPUs, and a focus on real-time routing** is less common.

## 3. Multi-replica routing and latency prediction

| System | Source | Core idea | Relation to HeteroServe |
|---|---|---|---|
| **Lodestar** ✅ | arXiv 2606.00946 (2026/05, Lim et al.) | An online-learning reward predictor that predicts each instance's TTFT etc. from a cluster snapshot (instance state, request features, observed performance); learns in about 5 minutes; up to 4.38× lower TTFT on heterogeneous clusters | **The most direct competitor**. It predicts point estimates / reward; HeteroServe can emphasize violation probability and calibration |
| **Astrolabe** | arXiv 2508.03611 | Randomly samples two instances, queries each one's prediction sidecar, and sends to the one predicted to be faster (prediction-guided P2C) | Very close to "P2C + prediction" in this project's ablation; should be listed as a baseline or a comparison point |
| **PreServe** | arXiv 2504.03702 | Hierarchical prediction: predicts each instance's short-term load, and considers both current and expected load when routing | Another approach to load prediction |
| **Intelligent Router for LLM Workloads** | arXiv 2408.13510 | Argues that cross-instance load balancing reduces latency more than single-instance optimization; routes with a learned method | Supports the motivation |
| **Multiplicative KV-aware routing** | arXiv 2603.15202 | Instance score = KV metric (number of new prefill tokens) × load metric (batch size) | A simple, effective token-aware baseline |
| **LARRY** | arXiv 2410.17840 | Reorders the queue inside the engine based on expected resource usage and load | Engine layer, complementary to routing |
| **Ray Serve PrefixCacheAffinityRouter** | Ray 2.49+ docs / Anyscale blog | A character-level prefix tree estimates each replica's cache contents, and the request is sent to the replica with the longest common prefix; when that does not help, it falls back to P2C. There are also KV-event-aware and token-load-aware options | **A ready-made baseline on this project's implementation platform**; the custom request router API is still experimental |
| **llm-d / Gateway API Inference Extension** | Red Hat / K8s SIG | The EPP (External Processing Pod) routes based on the KV cache index of each vLLM replica | Another, K8s-native route |
| **vLLM production-stack** | vLLM project | KV-cache-oriented routing; plans to reuse AIBrix components | Background |

## 4. Latency modeling and simulation

| System | Source | Core idea | Relation to HeteroServe |
|---|---|---|---|
| **Vidur** | MLSys '24 (arXiv 2405.05465), Microsoft | A small amount of operator profiling + prediction models to simulate TTFT, TBT, and throughput; the authors report error < 9%; open source | Its "operator-level profiling → prediction" method can be borrowed to build the Latency Predictor; it can also serve as an offline simulator for large-scale experiments |

## 5. Tail latency and risk-aware scheduling (corresponds to V3)

| System | Source | Core idea | Relation to HeteroServe |
|---|---|---|---|
| **QUARTZ** ✅ | ACL Findings 2026 (Liu et al., Zhejiang University) | Uses lightweight router-visible features (prompt length, cache hits, decoding parameters) to predict **quantiles** of service time, routes to the worker with the smallest predicted tail completion time, and does SLO-oriented admission and queueing; implemented in SGLang | **The closest prior work for V3**. Differences: it handles heterogeneous **workloads**, while this project handles heterogeneous **hardware**; it uses quantiles, while this project aims for calibrated violation probabilities |
| **MAPS** | arXiv 2609.15359 | Uses conformal prediction to turn point estimates of output length into intervals, biased toward penalizing underestimation | The conformal method can be borrowed directly for V3 |
| **Tail-inflated expectation** | arXiv 2604.00499 | Fits output length with a log-t distribution, and does SJF with a tail-inflated expected value | Length-distribution modeling |
| **Beyond Prediction: Tail-Aware Scheduling** | Microsoft Research / arXiv 2606.18431 | Argues that predictive scheduling is fragile under distribution shift; uses soft priority boosting instead | **An opposing view**; the paper needs to discuss the degradation when predictions are inaccurate |
| **WISP** | arXiv 2601.11652 | Even when mean latency predictions are accurate, guard time is still needed to avoid tail violations | Supports the argument that "predicting only the mean is not enough" |
| **Tempo** | arXiv 2504.20068 | Mixed SLOs; conservative scheduling avoids violations but sacrifices resources for other requests | The trade-off in the risk threshold |

## 6. Output length prediction

| System | Source | Core idea |
|---|---|---|
| **Learning to Rank** | NeurIPS '24 (arXiv 2408.15792, Fu et al.) | Instead of predicting the exact length, predicts the relative ranking (ListMLE), approximating SJF/SRTF |
| **S³** | (cited by the above) | Treats length prediction as a classification problem using DistilBERT/OPT |
| **PARS** | arXiv 2510.03243 | Pairwise learning-to-rank, integrated into vLLM; points out that exact length prediction still has large errors |

> Implication for this project: $L_{out}$ cannot be predicted accurately. V2 can start with the dataset distribution or a simple classifier, and V3 incorporates length uncertainty into the violation probability estimate, which is exactly the reason to work with a "probability" rather than a "point estimate".

## 7. Engineering implementation topics

### 7.1 vLLM on RTX 5060 (sm_120 / Blackwell)
- The community has reported that the official PyPI wheels and Docker images have produced `no kernel image` errors on the RTX 50 series ([vLLM issue #35432](https://github.com/vllm-project/vllm/issues/35432), [v0.9.0 on 5090](https://discuss.vllm.ai/t/docker-image-vllm-vllm-openai-v0-9-0-doesnt-work-on-5090/761)).
- The common fix is to build from source with CUDA ≥ 12.8 and `TORCH_CUDA_ARCH_LIST="12.0"`.
- The closest is a report on the RTX 5060 Ti (vLLM 0.17, WSL2): FlashAttention does not support sm_120, so Triton attention must be used instead; AWQ must be paired with bfloat16 ([field report](https://discuss.vllm.ai/t/field-report-awq-on-rtx-5060-ti-sm-120-blackwell-awq-marlin-triton-attn-working/2463)).
- **Impact**: the 5060 and the 4090 may use different attention backends, which is itself a source of latency differences, so the backend must be recorded during profiling. The step 1 smoke test should confirm this first.

### 7.2 vLLM + HAMi
- There is no official documentation on combining the two. HAMi limits each pod's GPU memory by intercepting CUDA APIs in user space, but **does not partition compute** (when multiple pods share a GPU, the driver time-slices them).
- Community reports: at startup vLLM checks that available GPU memory ≥ `gpu_memory_utilization × total GPU memory`, which often fails when a GPU is shared; under HAMi, it is currently unclear whether this check sees the pod limit or the physical total.
- **Conclusion**: keep the proposal's approach, in which each vLLM pod has a whole GPU to itself, and verify this in step 1.

### 7.3 Ray Serve custom request router
- Since Ray 2.49, custom request routers are supported (experimental) and can be configured via `request_router_class`; the docs provide mixins such as `LocalityMixin`.
- HeteroServe's router can be implemented by subclassing this API, with `PowerOfTwoChoicesRequestRouter` and `PrefixCacheAffinityRouter` used directly as baselines.

---

## 8. Suggested changes to the proposal

1. **Related work section**: add a "heterogeneous GPU routing" subsection that directly compares Lodestar, GoodServe, AIBrix SLO routing, QUARTZ, and Astrolabe.
2. **Repositioning the research contribution**:
   - Emphasize "routing by calibrated SLO violation probability" and "heterogeneity on consumer GPUs dominated by KV capacity".
   - Remove or tone down the claim of "the first token-weighted / GPU-aware routing".
3. **Expanding the baselines**: P2C, PrefixCacheAffinityRouter (built into Ray), prediction-guided P2C (Astrolabe-style), profiling-based SLO routing (AIBrix-style); add Lodestar / GoodServe if they are open source.
4. **New evaluation**: degradation experiments under prediction errors (distribution shift), responding to the challenge raised by "Beyond Prediction".
5. **V3 method**: following QUARTZ (quantiles) and MAPS (conformal), use conformal / quantile regression to produce violation probabilities, and report calibration metrics.

## 9. Papers to read closely next (in priority order)

1. Lodestar (arXiv 2606.00946) — feature design, heterogeneous cluster setup, whether it is open source
2. GoodServe (arXiv 2605.16867) — problem definition and how much it overlaps with this project
3. QUARTZ (ACL Findings 2026) — quantile predictor and admission control
4. AIBrix SLO routing docs and source code — whether it can be used directly as a baseline
5. Astrolabe (arXiv 2508.03611) — implementation details of prediction-guided P2C
6. Vidur (arXiv 2405.05465) — profiling method, for the Latency Predictor
7. QLM (arXiv 2407.00047) — queue modeling

---

## References

- Mélange: https://arxiv.org/abs/2404.14527
- Helix: https://arxiv.org/abs/2406.01566
- HexGen: https://arxiv.org/abs/2311.11514 ; HexGen-2: https://arxiv.org/abs/2502.07903
- ThunderServe: https://arxiv.org/abs/2502.09334
- Demystifying Cost-Efficiency over Heterogeneous GPUs: https://arxiv.org/abs/2502.00722
- GoodServe: https://arxiv.org/abs/2605.16867
- AIBrix heterogeneous GPU: https://aibrix.readthedocs.io/latest/features/heterogeneous-gpu.html ; AIBrix paper: https://arxiv.org/abs/2504.03648
- Lodestar: https://arxiv.org/abs/2606.00946
- Astrolabe: https://arxiv.org/abs/2508.03611
- PreServe: https://arxiv.org/abs/2504.03702
- Intelligent Router: https://arxiv.org/abs/2408.13510
- Multiplicative KV-aware routing: https://arxiv.org/abs/2603.15202
- LARRY: https://arxiv.org/abs/2410.17840
- Llumnix: https://arxiv.org/abs/2406.03243
- QLM: https://arxiv.org/abs/2407.00047
- Aladdin: https://arxiv.org/abs/2405.06856
- SLOs-Serve: https://arxiv.org/abs/2504.08784
- SLO-Aware Scheduling for LLM Inferences: https://arxiv.org/abs/2504.14966
- SCORPIO: https://arxiv.org/abs/2505.23022
- TaiChi: https://arxiv.org/abs/2508.01989
- Vidur: https://arxiv.org/abs/2405.05465
- QUARTZ: https://aclanthology.org/2026.findings-acl.1888.pdf
- MAPS: https://arxiv.org/abs/2609.15359
- Tail-inflated expectation: https://arxiv.org/abs/2604.00499
- Beyond Prediction: https://arxiv.org/abs/2606.18431
- WISP: https://arxiv.org/abs/2601.11652
- Tempo: https://arxiv.org/abs/2504.20068
- Learning to Rank: https://arxiv.org/abs/2408.15792
- PARS: https://arxiv.org/abs/2510.03243
- Ray Serve prefix-aware router: https://docs.ray.io/en/latest/serve/llm/prefix-aware-request-router.html
- Ray Serve routing policies: https://docs.ray.io/en/latest/serve/llm/architecture/routing-policies.html
- Anyscale custom routing blog: https://anyscale.com/blog/ray-serve-faster-first-token-custom-routing
- llm-d KV-cache-aware routing: https://developers.redhat.com/articles/2025/10/07/master-kv-cache-aware-routing-llm-d-efficient-ai-inference
- DistServe (OSDI '24), Splitwise (ISCA '24), Andes (arXiv 2404.16283): the original papers were not opened directly in this search; confirm before citing
