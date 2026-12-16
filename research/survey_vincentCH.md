<!-- Source: https://hackmd.io/@vincentCH/rkkw56bpfe (re-captured 2026-11-25, content not modified; adds the 11/24 notes and FlexLLM. For the 2026-11-22 version see the git history). For the evaluation of the survey see survey_vincentCH_review.md; for the response to the 11/24 notes see notes_1124_response.md -->

> **Scope of this mirror**: captured 2026-11-25. It does **not** contain the HackMD's "12/06 notes: implementation and experiment plan" (stages 1.1–2.4), which defines the current experiments; for that, see the HackMD itself and the item-by-item mapping in `docs/status.md`.

# Virtualization Project


## 11/24 Notes
### Motivation/Goals
* Under "highly asymmetric hardware specs (12 small 8GB GPUs + 3 large 24GB GPUs)", what concrete disasters would directly applying an existing homogeneous scheduler cause?
* Given the structural gap between the two GPU generations in the different inference phases, what is the core pain point this project really needs to solve
    * Mainly focusing on metrics such as TTFT, TOPT, tail latency...
* At what level do we hope to design the mechanism?
    * Obtain the various real-time parameters of the GPUs, then do request routing according to linear programming (testing out a set of parameters)
    * Just do request routing of the inputs, or is additional design also needed?


### What to achieve
* Consider the various factors, and analyze how exactly these factors affect things
* Model the various factors as a linear programming mathematical model

### The optimization objective question
* SLO should be a hard threshold, not the objective to optimize; our objective should be to maximize or minimize what, subject to meeting the SLO threshold? 
    * Cauchy and FlexLLM maximize monetary cost-efficiency subject to meeting the SLO threshold, but we have no monetary cost issue here
    * Demystifying does not consider SLO; it simply maximizes monetary cost-efficiency
    * SplitQuant maximizes throughput subject to quality and precision thresholds
* Although we have no monetary cost issue, should we still assume a value? Or are there other maximization/minimization objectives? 

### Key factors affecting allocation
* Input length (known)
* Output length (unknown)
    * Should we handle it, with a preliminary prediction? 
    * Or not handle it
* Number of queued requests
* Remaining KV Cache
* Token-level load
* Cache affinity (Prefix Cache)
* And more...


### Linear programming mathematical model
* How exactly should we build it? 
    * Taking Cauchy as an example, for a combination it measures how many tokens/hour it can generate if it is to meet a specific SLO threshold, and thereby converts the environment parameters into a mathematical model
![image](https://hackmd.io/_uploads/HkYpnZm1Xx.png)
* So should we also build it with a similar method?
    * So we first need to decide what our optimization objective is?
    * But if we consider too many parameters, can it be built this way? Are there other reference papers?


### Questions about the existing information
* Right now AI has generated a lot of derivations (model.md), but it feels like they do not address the problem; I am not sure what concrete use those derivations have; the core problems should be the ones mentioned above
* On whether HAMi slicing is reasonable: does it really make sense to slice a 24GB 4090 into three 8GB parts
* When running inference on a small model, a single inference takes very little time, so the latency may come not only from the model itself but also from Ray Serve's request routing mechanism; pay attention to this when measuring

---

## LLM serving survey

### Paper references
#### Demystifying
> Demystifying Cost-Efficiency in LLM Serving over Heterogeneous GPUs (ICML 2025)

* The core contribution is using quantitative data to demonstrate the complementary advantages of heterogeneous GPUs, and using a MILP algorithm to automate optimal hardware rental and request dispatch
* It ran extensive quantitative tests on different GPUs; besides Throughput, Latencies, etc., it also incorporated the cost factor of rent
* It also explores the differing properties of compute-bound requests (Prefill-bound / long input, short output) and memory-bandwidth-bound requests (Decode-bound / short input, long output)
* It proposes a MILP algorithm; simply put, it solves a purely mathematical optimization problem and then applies it in practice to engineering

:::info
This is the basic version of the problem; is what we want to do basically just replicating this paper? 
:::

#### Cauchy
> Cauchy: A Cost-Efficient LLM Serving System through Adaptive Heterogeneous Deployment

* The first approach to combine phase disaggregation with heterogeneous GPU matching; in plain terms, the Prefill phase (first-token generation) is done on one type of GPU, then the data is moved to another GPU, and the Decode phase (token-by-token generation) is done on that other GPU
* Everything else is practical engineering design
* This paper has metrics such as Goodput, E2E Request Latency, Time-to-First-Token, Time-Between-Tokens whose usage we can refer to (the previous paper does not)

:::info
It feels like this could be an advanced extension built on top of the previous paper
:::


#### SplitQuant
> SplitQuant: Resource-Efficient LLM Offline Serving on Heterogeneous GPUs via Phase-Aware Model Partition and Adaptive Quantization
* The first to bring the following three key dimensions into the same mathematical model for joint optimization (Co-optimization)
    * "Adaptive Mixed-Precision Quantization"
    * "Phase-Aware Model Partitioning"
    * "Micro-Batch Sizing"
* These are parameterized into an integer linear programming (ILP) problem and solved
* But this paper is about offline serving, not online serving. Its objective is to maximize system throughput, not anything SLO-related

:::info
If we want to do more, we should probably also go in a similar direction, taking factors from multiple dimensions into account at the same time for optimization
:::

#### FlexLLM
> FlexLLM: Flexible and Cost-Efficient LLM Serving with Heterogeneous GPUs
* A further version of Demystifying, introducing an SLO-Aware selection optimizer

### datasets
#### [Azure](https://github.com/Azure/AzurePublicDataset)
* Contains rich distributions of long/short inputs/outputs, and also carries real temporal arrival waveforms
* The first choice for testing under traffic fluctuations or dynamic requests
* Used in Cauchy, Demystifying

#### [cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail)
* Long input, short output
* Used in SplitQuant

#### [LongWriter](https://huggingface.co/datasets/zai-org/LongWriter-6k)
* Short input, long output
* Used in Cauchy

#### [shareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/main)
* Classic Balanced Input-Output conversations
* There are a bit too many versions and I am not sure which one exactly; maybe don't use it for now
* Used in Cauchy, Demystifying, SplitQuant

