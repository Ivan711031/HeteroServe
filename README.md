# HeteroServe

在異質 GPU 叢集（12 × RTX 5060 + 3 × RTX 4090，AI Maker K8s）上做 SLO 感知的 LLM 推論排程。
計畫書見 [docs/proposal.md](docs/proposal.md)。

## 目錄

```
docs/proposal.md              計畫書
research/literature_survey.md 文獻調查（相關研究、競爭者、baseline 建議）
research/env_check.md         正式機唯讀檢查紀錄
k8s/namespace.yaml            專用 namespace（heteroserve）
k8s/smoke/vllm-smoke.yaml.tmpl  第 1 步：單卡 vLLM pod 範本（HAMi 獨佔整張卡）
scripts/render_smoke.sh       由範本產生 5060 / 4090 的 pod YAML
scripts/smoke_check.sh        驗證 pod：顯存、API、metrics
profiling/sweep.py            第 2 步：TTFT / TPOT 掃描，輸出 CSV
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

IMAGE=vllm/vllm-openai:<支援 sm_120 / CUDA 12.8 的版本> \
MODEL=Qwen/Qwen2.5-3B-Instruct \
scripts/render_smoke.sh

# 先檢查產生的 YAML，再部署
kubectl apply -f k8s/smoke/rendered/vllm-smoke-5060.yaml
kubectl apply -f k8s/smoke/rendered/vllm-smoke-4090.yaml
kubectl -n heteroserve get pods -w

scripts/smoke_check.sh vllm-smoke-5060 18000
scripts/smoke_check.sh vllm-smoke-4090 18001
```

要特別看 `smoke_check.sh` 第 2 段：容器內 `nvidia-smi` 看到的顯存應該是整張卡
（5060 約 8 GB、4090 約 24 GB），不是 1/8。如果被限制住，要跟管理者協調。

待確認事項：
- [ ] 支援 sm_120 的 vLLM 映像版本
- [ ] GPU 節點能否連到 Hugging Face；不行的話模型放哪（NFS / S3 / PVC）
- [ ] `hami-webhook`、`gpu-toleration-webhook` 會怎麼改寫 pod

## 第 2 步：單卡 profiling

```bash
pip install -r profiling/requirements.txt
kubectl -n heteroserve port-forward pod/vllm-smoke-5060 18000:8000 &

python profiling/sweep.py --url http://localhost:18000 --gpu rtx5060 \
  --in-lens 128,512,1024,2048,3072 --out-lens 64,256,1024 \
  --concurrency 1,4,16,64 --requests-per-point 32 \
  --out results/profile_rtx5060.csv
```

4090 同樣跑一次（`--gpu rtx4090`，port 18001）。兩份 CSV 用來擬合各 GPU 的
prefill / decode throughput 與負載下的退化曲線（計畫書 4.3 節）。

## 下一步

- 用一般 Pod 自建 Ray head / worker（1 × 5060 + 1 × 4090 起步）
- Ray Serve + vLLM，預設 P2C 路由當 baseline
- 自訂 router，從 V1 Queue Model 開始
