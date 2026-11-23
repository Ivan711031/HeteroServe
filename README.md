# HeteroServe

在異質 GPU 叢集（12 × RTX 5060 + 3 × RTX 4090，AI Maker K8s）上做 SLO 感知的 LLM 推論排程。
計畫書見 [docs/proposal.md](docs/proposal.md)。

## 目錄

```
docs/proposal.md              計畫書
research/literature_survey.md 文獻調查（相關研究、競爭者、baseline 建議）
research/env_check.md         正式機唯讀檢查紀錄
research/survey_vincentCH*.md  vincentCH 的 survey（原文）與評估
k8s/namespace.yaml            專用 namespace（heteroserve）
k8s/smoke/vllm-smoke.yaml.tmpl  第 1 步：單卡 vLLM pod 範本（HAMi 獨佔整張卡）
scripts/render_smoke.sh       由範本產生 5060 / 4090 的 pod YAML
scripts/smoke_check.sh        驗證 pod：顯存、API、metrics
profiling/sweep.py            第 2 步：TTFT / TPOT 掃描（closed-loop），輸出 CSV
profiling/loadgen.py          開迴路負載產生器：Azure trace 重播 / Poisson（量 SLO 容量、比較路由器）
profiling/test_*.py           上面兩支的自我檢查（假 vLLM server，不需要 GPU）
scripts/fetch_azure_trace.sh  下載 Azure LLM inference trace 2023 並檢查 sha256
analysis/kv_capacity.py       選模型用：估算各候選模型在 5060 / 4090 上剩多少 KV（估算，不是量測）
analysis/upper_bound.py       固定硬體下的分配 LP、兩卡型閉式解、round-robin 容量（docs/model.md）
docs/model.md                 系統模型、推導、事先寫定的預測 P1–P4
docs/research_log.md          研究紀錄（各階段的檢查與結果）
results/                      實驗結果（不進版控）
```

## 部署前的注意事項

- 這是**共用的正式叢集**，kubeconfig 是 admin 權限。部署前先取得管理者同意並約好時段。
- 只在 `heteroserve` namespace 內操作，**不安裝 operator、不改叢集層級設定**。
- kubectl 在正式機（CTAI-MainServer）上執行；本 repo 需要先複製到正式機，或在正式機上 `git clone`。
- 實驗結束後清除：`kubectl delete ns heteroserve`。

## 第 1 步：單卡冒煙測試

目標：確認 vLLM 能在 HAMi 底下獨佔整張卡，5060（sm_120）能正常跑。

```bash
kubectl apply -f k8s/namespace.yaml

MODEL=Qwen/Qwen2.5-3B-Instruct scripts/render_smoke.sh   # 預設 IMAGE=vllm/vllm-openai:v0.32.0-x86_64-cu129

# 先檢查產生的 YAML，再部署
kubectl apply -f k8s/smoke/rendered/vllm-smoke-5060.yaml
kubectl apply -f k8s/smoke/rendered/vllm-smoke-4090.yaml
kubectl -n heteroserve get pods -w

scripts/smoke_check.sh vllm-smoke-5060 18000
scripts/smoke_check.sh vllm-smoke-4090 18001
```

要特別看 `smoke_check.sh` 第 2 段：容器內 `nvidia-smi` 看到的顯存應該是整張卡
（5060 約 8 GB、4090 約 24 GB），不是 1/8。如果被限制住，要跟管理者協調。

### vLLM 映像選擇（2026-11-20 調查）

| 映像 | CUDA | 需要的 driver | 5060（595） | 4090（550） |
|---|---|---|---|---|
| `v0.34.0`（latest） | 13.0.2 | ≥ 580 | ✅ | ❌ CUDA 13 無法在 550 上執行 |
| **`v0.32.0-x86_64-cu129`**（預設） | 12.9.1 | ≥ 525（minor version compat） | ✅ | ⚠️ 要設 `NVIDIA_DISABLE_REQUIRE=true` |

- 兩個映像的 `TORCH_CUDA_ARCH_LIST` 都是 `7.5 8.0 8.6 8.9 9.0 10.0 12.0`，同時包含 4090（8.9）與 5060（12.0）。
- v0.32.0 是最後一個提供 CUDA 12.9 的版本，之後官方只出 CUDA 13。
- 兩種卡要用**同一個映像**，否則 vLLM 版本差異會混進實驗結果。
- 長期解法是請管理者把 4090 節點的 driver 升到 ≥ 580，就能改用最新版。這會改動正式節點，需管理者決定。
- 映像約 11 GB（壓縮後），第一次拉取會比較久。
- 4090 在 minor version compatibility 下，執行期 JIT 編譯（例如 FlashInfer）可能出問題；冒煙測試時要看 log。

待確認事項：
- [x] 支援 sm_120 的 vLLM 映像版本（見上表，仍需冒煙測試實際驗證）
- [ ] 4090 在 driver 550 + CUDA 12.9 映像下能否正常啟動與推論
- [ ] GPU 節點能否連到 Docker Hub 拉映像
- [ ] GPU 節點能否連到 Hugging Face；不行的話模型放哪（NFS / S3 / PVC）
- [ ] `hami-webhook`、`gpu-toleration-webhook` 會怎麼改寫 pod

## 第 2 步：單卡 profiling

```bash
pip install -r profiling/requirements.txt
kubectl -n heteroserve port-forward pod/vllm-smoke-5060 18000:8000 &

python profiling/sweep.py --url http://localhost:18000 --gpu rtx5060 \
  --in-lens 128,512,1024,2048,3072 --out-lens 64,256,1024 \
  --concurrency 1,4,16,64 --rounds 4 \
  --out results/profile_rtx5060.csv
```

4090 同樣跑一次（`--gpu rtx4090`，port 18001）。兩份 CSV 用來擬合各 GPU 的
prefill / decode throughput 與負載下的退化曲線（計畫書 4.3 節）。

每次執行產生三個檔：每筆請求的 CSV、每個組合的 `_points.csv`（KV 使用率、preemption 等 server 端指標）、
`_meta.json`（指令、時間、vLLM 版本、`num_gpu_blocks`）。分析只用 `phase=steady` 的請求。
改動 `sweep.py` 後先跑自我檢查（假 server，約 3 秒）：`python profiling/test_sweep.py`。

## 開迴路負載（量 SLO 容量、比較路由器）

```bash
scripts/fetch_azure_trace.sh        # data/AzureLLMInferenceTrace_{conv,code}.csv
python profiling/loadgen.py --url http://localhost:18000 --gpu rtx5060 \
  --trace data/AzureLLMInferenceTrace_conv.csv --speed 0.5 --duration 600 \
  --out results/conv_5060.csv
```

`--speed` 調整到達率（trace 原始平均 5.53 req/s）。in+out 超過 `--max-model-len` 的請求會截短輸入，筆數記在 `_meta.json`。
每筆請求記錄 `lag_s`（實際送出比排定晚多少）；lag 變大代表 client 端跟不上，結果不能用。

## 下一步

- 用一般 Pod 自建 Ray head / worker（1 × 5060 + 1 × 4090 起步）
- Ray Serve + vLLM，預設 P2C 路由當 baseline
- 自訂 router，從 V1 Queue Model 開始
