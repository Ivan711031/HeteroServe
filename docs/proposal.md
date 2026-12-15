# HeteroServe: LLM Inference on a Consumer-Grade Heterogeneous GPU Cluster — Measurement, Routing, and Capacity

> **Historical (2026-11-20)**: superseded by the [HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe) plan and `docs/model.md`; current progress is in `docs/status.md`. Since then: the design moved to KubeRay, which needs the operator its "install no operator" rule excluded (not installed on the cluster as of 2026-12-16, so cluster runs use `profiling/fleet.py` as the router); vLLM runs on the 5060 (sm_120), and the routing comparisons use the LP bounds of `analysis/upper_bound.py` instead of an offline simulation. Kept for the record; the body is unchanged.

**Project Proposal v2**
Experimental platform: AI Maker Kubernetes cluster (actually available: 12 × RTX 5060 8 GB, 3 × RTX 4090 24 GB)
Date: 2026-11-20

> v2 change notes: This project does not aim at publication, and there is no existing user traffic. It therefore changes from "first propose a new scheduling algorithm" to "**measure first, use existing tools first, and build only what the data proves is needed**". The original Queue Model / SLO risk model is kept as a candidate for Phase 3; whether to build it is decided by the data from the first two phases. For the literature survey, see [research/literature_survey.md](../research/literature_survey.md).

---

## 1. Abstract

The AI Maker cluster has 12 RTX 5060 (8 GB) and 3 RTX 4090 (24 GB) GPUs, which were almost unused over the past week. This combination of "many consumer GPUs with small VRAM + a few large GPUs" is very different from the datacenter GPUs commonly used in existing LLM serving research, but clusters of this kind are actually common in universities and labs.

This project aims to answer three practical questions:

1. **What can these GPUs do?** Which models is each of the 5060 / 4090 suited to run, how much load can each sustain, and is the bottleneck compute or VRAM (KV Cache)?
2. **Is off-the-shelf routing good enough?** How far are Ray Serve's built-in P2C and PrefixCacheAffinityRouter from ideal routing on this kind of heterogeneous cluster? Under which loads is the gap?
3. **Is the gap worth closing?** Only if point 2 measures a clear gap do we implement a targeted routing policy (for example, routing based mainly on KV capacity or prompt length), and quantify the improvement.

The main deliverables are: a reproducible **capacity and performance report**, a **heterogeneous LLM service** that can be deployed on the cluster in one step, and a **router comparison benchmark**.

---

## 2. Why this approach

- **No real traffic**: load can only be simulated with public datasets. In this situation, tuning a complex prediction model to its best on synthetic load has limited practical meaning; what is more valuable is building reliable knowledge of "how this kind of hardware behaves", and reusable tools.
- **Existing work already covers many ideas**: Lodestar, GoodServe, AIBrix's SLO routing, QUARTZ, and others already do "heterogeneous GPUs / latency prediction / SLO routing" (see the literature survey). Rather than redo them, we first use existing methods to measure how they perform on this cluster.
- **The simplest method may be enough**: if the 5060's bottleneck is KV Cache capacity, a simple rule such as "split traffic by prompt length" may capture most of the benefit. We will only know after measuring.

---

## 3. Research questions

- **Q1 (capacity)**: On 8 GB and 24 GB GPUs, how do the TTFT, TPOT, maximum concurrency, and throughput of the same model vary with prompt length and concurrency? Under what conditions does the 5060 go from "compute-bound" to "KV-capacity-bound"?
- **Q2 (gap of off-the-shelf routing)**: Under simulated load, how far is the goodput (throughput that meets the SLO) of off-the-shelf routers from oracle / ideal routing? In which load regimes (long-prompt fraction, arrival rate, bursts) is the gap concentrated?
- **Q3 (targeted improvement)**: If Q2 shows a clear gap, how much can a simple routing policy based on the Q1 measurement results recover? Are more complex models (waiting-time prediction, violation probability) still needed?

---

## 4. Cluster status (read-only check, 2026-11-14)

| Type | Available count | Nodes | VRAM per GPU | Driver |
|---|---|---|---|---|
| RTX 5060 | **12** | (names omitted) | 8 GB (8151 MiB) | 595.99.02 |
| RTX 4090 | **3** | (names omitted) | 24 GB (24564 MiB) | 550.144.03 |

- Kubernetes v1.29, managed by the cluster host; 1 GPU per node, all on the same private subnet.
- GPU sharing uses **HAMi 2.9** (each GPU is split into 8 shares, with VRAM limited by `libvgpu.so`).
- Knative, KServe, and Istio are installed; **Ray / KubeRay are not**.
- The cluster host has Prometheus and nvidia-gpu-exporter (`nvidia_smi_*`), but no DCGM.
- The other seven 4090 nodes are currently unavailable.

For the detailed record, see [research/env_check.md](../research/env_check.md).

---

## 5. Three-phase plan

### Phase 1: Capacity and performance characterization (Weeks 1–5)

**Goal**: answer Q1 and produce the capacity report.

1. **Environment validation (Weeks 1–2)**
   - Coordinate with the administrator to create a dedicated namespace `heteroserve`.
   - Find a vLLM image that runs on the RTX 5060 (sm_120). The community has reported `no kernel image` with the official image; FlashAttention does not support sm_120, so we may need to switch to Triton attention.
   - Verify that vLLM can exclusively occupy a whole GPU under HAMi (`nvidia.com/gpumem-percentage: 100`).
   - Tools: `k8s/smoke/`, `scripts/smoke_check.sh`.
2. **Model selection (Weeks 2–3)**
   - Candidates: BF16 models of about 1.5B–3B, and INT4 (AWQ/GPTQ) models of 7–8B.
   - Criteria: enough KV Cache must remain after loading the model on the 5060; both GPU types deploy the same model, so that requests can be routed across GPUs.
3. **Single-GPU profiling (Weeks 3–5)**
   - Sweep: input length 128–4096, output length 64–1024, concurrency 1–64 (`profiling/sweep.py`).
   - Record: p50/p99 of TTFT, TPOT, and E2E; throughput; KV Cache usage; vLLM queue length; attention backend.
   - Analysis:
     - Prefill / decode throughput of each GPU
     - The transition point at which the 5060 goes from compute-bound to KV-capacity-bound
     - The "maximum sustainable load within the SLO" of each GPU
     - How many 5060s 1 4090 is roughly equivalent to (depending on the load pattern)

**Deliverables**: the capacity report (charts + raw CSV), and performance-model parameters for each GPU type.

### Phase 2: Service deployment and comparison of off-the-shelf routing (Weeks 6–10)

**Goal**: answer Q2 and produce a usable service and benchmark.

1. **Deployment (Weeks 6–7)**
   - Build our own Ray head / workers from plain Pods (without installing the KubeRay operator and without changing cluster-level settings).
   - Ray Serve + vLLM, one replica per GPU, providing an OpenAI-compatible API.
   - State collection: Ray Serve and vLLM metrics go into Prometheus.
2. **Load generator (Weeks 7–8)**
   - Request lengths: the real length distribution of public conversation datasets (e.g. ShareGPT-like), plus a RAG-style load with a higher fraction of long prompts.
   - Arrivals: Poisson and bursty traffic; the arrival rate is swept from low load to beyond the cluster capacity.
   - SLO: several sets of TTFT / TPOT thresholds (strict / relaxed).
3. **Router comparison (Weeks 8–10)**
   - Round-Robin
   - Ray Serve default Power-of-Two-Choices
   - Ray Serve PrefixCacheAffinityRouter
   - Static split (by prompt length to the 5060 / 4090, with the threshold from Phase 1)
   - **Ideal upper bound**: offline simulation with the Phase 1 performance model to estimate the best goodput "with full hindsight", as a reference for the gap

**Deliverables**: a deployable service (manifests + documentation), router comparison results, and a gap analysis (which loads have the largest gap).

### Phase 3: Targeted improvement (Weeks 11–15, depending on Phase 2 results)

Which item to do is decided by the Phase 2 gap, **with no commitment in advance**:

| Phase 2 finding | What Phase 3 does |
|---|---|
| The gap is small (off-the-shelf routing is already close to the upper bound) | Do not write a new scheduler; instead work on service stability, autoscaling, and user documentation, and complete the capacity report |
| The gap is concentrated on long prompts / when KV is full | Implement capacity-aware routing: decide whether each replica can accept a request based on its KV usage and the prompt length |
| The gap is concentrated during load fluctuations / bursts | Implement waiting-time prediction (the original V2: a token-weighted queueing model), and route to the replica with the smallest predicted TTFT |
| Mean latency prediction is accurate, but tail latency still often violates the SLO | Only then build the original V3: violation-probability estimation (quantile regression / conformal), and check the calibration quality |

Implementation: Ray Serve's custom request router (Ray 2.49+, experimental API).

### Week 16: Wrap-up

Capacity report, benchmark results, deployment documentation, final report, and demo.

---

## 6. Evaluation metrics

- **Primary**: Goodput (requests per second that meet the TTFT and TPOT SLO), SLO attainment rate
- **Latency**: p50, p95, p99 of TTFT / TPOT
- **Capacity**: the maximum sustainable arrival rate of each GPU within the SLO; the conversion ratio between the 5060 and the 4090
- **Routing overhead**: routing decision time per request
- **Prediction quality** (if Phase 3 prediction is done): TTFT prediction error (MAE / MAPE); if violation probability is done, check calibration (reliability diagram, Brier score)

---

## 7. Expected deliverables

1. **Capacity and performance report**: measured characteristics of LLM inference on the RTX 5060 / 4090, directly answering "what this cluster can be used for".
2. **Deployable heterogeneous LLM service**: K8s manifests, Ray Serve configuration, deployment and teardown steps.
3. **Router comparison benchmark**: load generator, experiment scripts, and results, which anyone can rerun on the cluster.
4. **(If warranted) targeted routing policy**: built only if the data proves there is a gap, with the improvement quantified.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| The official vLLM image does not support the RTX 5060 (sm_120) | Validate this first in Weeks 1–2; find a community image or build our own (CUDA ≥ 12.8, `TORCH_CUDA_ARCH_LIST=12.0`) |
| Conflict between HAMi's and vLLM's VRAM allocation | The pod exclusively occupies a whole GPU; if that still fails, ask the administrator to temporarily exclude the experiment nodes from HAMi |
| The 5060's VRAM is too small, limiting the usable models | Small or quantized models; treat the capacity limit itself as a focus of measurement |
| There are only 3 4090s, and several 4090 nodes have been NotReady for a long time | Base the experiments on 3; additionally run experiments varying the number of 5060s (3 / 6 / 12) |
| A shared production cluster, and with admin privileges | Operate only in the `heteroserve` namespace, install no operator, and change no cluster settings; inform the administrator in advance; delete the namespace afterwards |
| No real traffic; synthetic load does not necessarily represent actual use | Sensitivity analysis with several length distributions and arrival patterns; conclusions state the load range they apply to |
| Phase 2 finds that off-the-shelf routing is already sufficient | This is also a valuable conclusion; spend the time on service usability and the report instead |

---

## 9. Schedule overview

| Weeks | Phase | Work | Deliverables |
|---|---|---|---|
| 1–2 | 1 | Coordinate resources; validate the vLLM image and HAMi | A single-GPU service that passes the smoke test |
| 2–3 | 1 | Model selection | The chosen model and rationale |
| 3–5 | 1 | Single-GPU profiling and analysis | **Capacity report** |
| 6–7 | 2 | Self-built Ray + Ray Serve + vLLM deployment | A working 15-GPU service |
| 7–8 | 2 | Load generator | A reproducible workload |
| 8–10 | 2 | Router comparison and gap analysis | **Routing benchmark results** |
| 11–15 | 3 | Targeted improvement based on the gap (or hardening the service) | Improvement results or service documentation |
| 16 | — | Wrap-up and report | Final report, demo |
