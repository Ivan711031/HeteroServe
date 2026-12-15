# Evaluation of vincentCH's survey: its usefulness for HeteroServe

> **Historical (2026-11-22)**: of its suggested steps, the Azure trace, trace replay (`loadgen.py --trace`) and the fixed-fleet LP bound were done; inter-node bandwidth was not measured. The project later switched from Qwen2.5-3B to 1.5B. Kept for the record; the body is unchanged.

Original: [survey_vincentCH.md](survey_vincentCH.md) (source https://hackmd.io/@vincentCH/rkkw56bpfe)
Evaluation date: 2026-11-22. Paper information was confirmed from abstracts and search results; the full texts were not read.

## Summary

| Item | Usefulness | Where it is used |
|---|---|---|
| **Azure LLM inference trace** | ⭐⭐⭐ most useful | Load generator for stage 2: fills the gap of "no real traffic" |
| **Demystifying (ICML '25)** | ⭐⭐⭐ | Measurement methodology for stage 1; its MILP can serve as the "ideal upper bound" for stage 2 |
| **LongWriter / cnn_dailymail** | ⭐⭐ | Extreme workloads: decode-heavy / prefill-heavy |
| **Cauchy (SoCC '25)** | ⭐⭐ | Its metric definitions can be used directly; whether P/D disaggregation is feasible depends on the inter-node network bandwidth |
| **ShareGPT** | ⭐⭐ | Conversational workload baseline, comparable with other papers |
| **SplitQuant** | ⭐ | Offline, partitions the model across GPUs; differs the most from this project's setting |

The greatest value of this survey is the **datasets** and **Demystifying**. The former solves our problem of having no real traffic; the latter is almost exactly what we need to do in stages 1 and 2.

---

## Item-by-item evaluation

### 1. Demystifying Cost-Efficiency in LLM Serving over Heterogeneous GPUs (ICML 2025, arXiv 2502.00722)

The survey's judgment that "what we want to do is basically replicating this paper" is **largely correct**, and it matches stages 1 and 2 of proposal v2. But there are two differences in setting:

- **The GPU mix is fixed**: the paper solves "which GPUs to rent, and how many of each", whereas our cluster is already 12 × 5060 + 3 × 4090. So in our case its MILP degenerates into the allocation problem of "**with fixed hardware, which GPU type each class of requests should be sent to**". This can serve exactly as the **ideal upper bound for stage 2**: solving this optimization with the performance data measured in stage 1 tells us how far existing routers are from optimal.
- **No rent**: the hardware is our own, so "tokens per dollar" is meaningless. We can use per-GPU throughput instead, or use the exporter's power data to compute tokens per joule.

**Can be borrowed directly**: the classification into prefill-bound (long input, short output) and decode-bound (short input, long output). The relative performance of the 5060 and the 4090 under these two kinds of workloads is likely the most important basis for "routing requests by type".

### 2. Cauchy (SoCC 2025)

- Core: prefill and decode are assigned to different types of GPUs, with the "GPU Combo" as the unit of configuration; the authors report up to 38.3% more tokens per dollar.
- **Its metric definitions can be used directly**: Goodput, E2E latency, TTFT, TBT. The proposal's evaluation metrics can be aligned with it.
- **Its feasibility for us is questionable**: P/D disaggregation has to transfer the KV Cache from the prefill GPU to the decode GPU. Each of our GPUs is on a **different node**, so the transfer can only go over the ordinary network. As a rough estimate, taking Qwen2.5-3B as an example, the KV per token is about 36 KB, and a 2048-token prompt is about 72 MB:
  - 1 GbE: about 0.6 seconds, which would eat most of the TTFT budget; not feasible
  - 10 GbE: about 0.06 seconds; worth considering
- **Recommendation**: list it as a candidate for stage 3, on the condition that the inter-node network bandwidth is confirmed first. This requires asking the administrator, or measuring it with iperf in stage 1.

### 3. SplitQuant (IEEE Cluster 2025; predecessor LLM-PQ, arXiv 2403.01136)

- Offline serving, targeting throughput, and it **partitions one model across multiple GPUs** as a pipeline, evaluated on T4, P100, V100, and A100.
- Our setting puts a full copy of the model on each GPU and does online serving, which is very different.
- **The only borrowable idea**: use different quantization precisions on different GPUs, e.g. INT4 on the 5060 and BF16 on the 4090. But this makes the output quality differ between the two sides and makes routing comparisons more complicated; **not recommended for the main line**.

### 4. Datasets

**Azure LLM inference trace (the most important)**
- The contents are the **arrival timestamps** of a real service and the **input / output token counts** of each request, without the text content.
  - 2023 version: two services, code and conversation (used by Splitwise, ISCA '24)
  - 2024 version: one week of data (used by DynamoLLM). Mirror records show that the 2024 conversation file was once removed; confirm in the official repo before use.
- **It fits our tooling exactly**: `profiling/sweep.py` already uses random token ids to control the input length precisely and `ignore_eos` to fix the output length, so we can **replay according to the trace's timing and token counts** without needing the original text.
- This changes the stage 2 workload from "Poisson + an assumed length distribution" to "real arrival waveform + real length distribution", which makes the conclusions much more credible.

**LongWriter-6k / cnn_dailymail**
- They are decode-heavy and prefill-heavy extreme workloads respectively, suitable for testing the effect of "routing requests by type".
- Since we only need the lengths, we can also extract the token length distributions directly from these two datasets.

**ShareGPT**
- The survey mentions "there are a bit too many versions, not sure which one". The one commonly used in vLLM's official benchmarks is `ShareGPT_V3_unfiltered_cleaned_split.json` in that HF repo; use this version so that the results are easier to compare with other papers (confirm the file name when downloading).

---

## Suggested next steps

1. **Change the stage 2 workload in the proposal** to be primarily Azure trace replay, with ShareGPT / LongWriter / cnn_dailymail for sensitivity analysis.
2. **Add a trace replay mode to the load generator**: read a CSV (timestamp, ContextTokens, GeneratedTokens) and send requests according to the timestamps.
3. **The ideal upper bound for stage 2** adopts a Demystifying-style optimization (request allocation under a fixed GPU mix).
4. **Add inter-node network bandwidth measurement to stage 1**, to decide whether Cauchy-style P/D disaggregation is worth including in stage 3.
5. **Read the full text of Demystifying**, especially the measurement methodology and the MILP formulation; this is the paper most worth reading closely.

## References

- Demystifying: https://arxiv.org/abs/2502.00722
- Cauchy (SoCC '25): https://zhangmenghao.github.io/papers/SoCC2025-Cauchy.pdf
- SplitQuant: https://i.cs.hku.hk/~cwu/papers/jtzhao-cluster25.pdf ; LLM-PQ: https://arxiv.org/abs/2403.01136
- Azure Public Dataset: https://github.com/Azure/AzurePublicDataset
- LongWriter-6k: https://huggingface.co/datasets/zai-org/LongWriter-6k
- cnn_dailymail: https://huggingface.co/datasets/abisee/cnn_dailymail
- ShareGPT: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered
