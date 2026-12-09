# HeteroServe

在異質 GPU 叢集（12 × RTX 5060 + 3 × RTX 4090，AI Maker K8s）上用 KubeRay + Ray Serve 做 LLM 推論，
比較路由策略，並比較 HAMi GPU 切片（把 4090 切成接近 5060 大小的 vGPU）與實體異質卡。
計畫書見 [docs/proposal.md](docs/proposal.md)。

- **現況（HackMD 12/06 計畫逐項對照）**：[docs/status.md](docs/status.md)
- **English overview**（architecture, findings, method）：[docs/overview.md](docs/overview.md)

> **以 HackMD 為準**：專題的問題與目標以 [vincentCH 的 HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe)（repo 內鏡像 `research/survey_vincentCH.md`）為正確定義。
> 跟它衝突的內容（例如 `docs/model_v2_nu.md`、`docs/router.md` 以飽和吞吐量 ν 為主線）以 HackMD 為準，對照見 [research/notes_1124_response.md](research/notes_1124_response.md)。

## 目錄

```
docs/proposal.md              計畫書
research/literature_survey.md 文獻調查（相關研究、競爭者、baseline 建議）
research/env_check.md         正式機唯讀檢查紀錄
research/survey_vincentCH*.md  vincentCH 的 survey（原文）與評估
k8s/namespace.yaml            專用 namespace（heteroserve）
k8s/networkpolicy.yaml        namespace 預設只接受同 namespace 的連入
k8s/smoke/vllm-smoke.yaml.tmpl  第 1 步：單卡 vLLM pod 範本（HAMi 顯存比例、算力都可設定）
scripts/render_smoke.sh       由範本產生 5060 / 4090 整張卡的 pod YAML
scripts/render_slices.sh      由範本產生「一張 4090 切 K 份」的 pod YAML（HAMi 切片實驗）
k8s/kuberay/raycluster.yaml   KubeRay RayCluster：5060、4090、4090 切片三種 worker group
k8s/kuberay/Dockerfile        Ray 2.60.0 + vLLM 0.29.0（CUDA 12.9）映像
k8s/profiling/                叢集內負載 pod 與 Service 範本（scripts/profile_incluster.sh）
scripts/validate_manifests.py 不連叢集，用 KubeRay CRD schema 檢查上面的 YAML
scripts/smoke_all.sh          第 1 步：一個指令跑完冒煙測試（5060、4090、4090 切片、NetworkPolicy）
scripts/smoke_check.sh        驗證一個 pod：顯存、vLLM 版本、API、metrics
scripts/check_no_cluster_info.sh  commit 前檢查結果檔裡有沒有 IP、節點名稱、token
profiling/sweep.py            第 2 步：TTFT / TPOT 掃描（closed-loop），輸出 CSV
profiling/loadgen.py          開迴路負載產生器：Azure trace 重播 / Poisson（量 SLO 容量、比較路由器）
profiling/capacity.py         HackMD 1.1：每種卡、每個長度分桶在 SLO 下的最大到達率 C（scripts/profile_incluster.sh MODE=capacity）
profiling/fleet.py            多卡分流比較（負載產生器兼路由器）：rr、weighted、p2c、prefix、lp、lp_admit、hetero；--sessions 多輪對話
profiling/sharegpt_sessions.json  ShareGPT 多輪對話的長度序列（HackMD 2.3 的負載，analysis/sharegpt_sessions.py 產生）
profiling/test_*.py           上面兩支的自我檢查（假 vLLM server，不需要 GPU）
scripts/fetch_azure_trace.sh  下載 Azure LLM inference trace 2023 並檢查 sha256
scripts/fetch_sharegpt.sh     下載 ShareGPT V3 並檢查 sha256（只有重產 sharegpt_sessions.json 時要）
analysis/kv_capacity.py       選模型用：估算各候選模型在 5060 / 4090 上剩多少 KV（估算，不是量測）
analysis/upper_bound.py       三個參考速率 Λ_RR ≤ Λ_pool ≤ Λ_thr、分配 LP、類別合併（docs/model.md 第 5 節；推導在 docs/model_v2_nu.md）
analysis/estimate.py          由量測估計 ν̂、μ̂、C（D18–D20）、最大穩定速率，以及 P1–P8 的判定（資料出現前寫定）
analysis/fleet_plan.py        由 ν 或 C 解 LP，產生分流計畫（plan JSON）
analysis/fleet_report.py      多卡結果：達成率、goodput、token goodput、每分桶 p95（--hackmd）
analysis/test_capacity.py     第一階段工具的檢查（D18–D20、退回、plan、超載時 hetero 不漏請求）
analysis/multirouter_sim.py   多個路由器時 in-flight 估計與閘門的模擬（docs/router.md 第 11 節）
analysis/twin.py              校準過的 vLLM 步進模型：在量 C 之前預測 SLO 容量、回放真實多卡結果（docs/twin.md）
docs/model.md                 v3：依 HackMD 的問題、SLO 下的 LP 模型、預測 Q1–Q4
docs/model_v2_nu.md           v2（已取代）：以飽和吞吐量 ν 為主線的推導與事先寫定的預測 P1–P8（第 7 節是 HAMi 切片）
docs/slo_proposal.md          SLO 門檻提案（T_TTFT、T_TPOT、α），待團隊決定
docs/router.md                異質感知路由器（SB）與過時狀態：模型、定理、預測
analysis/routesim.py          路由的離散事件模擬器（docs/router.md 的模型；test_routesim.py 檢查）
serving/policy.py             第二階段的路由策略（HackMD 2.1–2.4）：fleet.py 與 hetero_router.py 共用
serving/hetero_router.py      Ray Serve 2.60 自訂 RequestRouter：SB 路由器，給 profiles 時改用 policy.py
serving/fake_vllm.py          本機 vLLM 模擬器（continuous batching、KV、搶佔）：送上叢集前檢查工具，結果不是數據；twin 用同一個 Engine
scripts/emu_fleet.sh          在模擬器上跑 fleet.py（2 × 5060 + 1 × 4090），結果放 results/emulator/
serving/mock_llm.py           假的 LLM deployment，在本機（不用 GPU）測路由器（跟模擬器同一個 processor sharing）
serving/stale_exp.py          多個路由器、過時快取：模擬器 vs 真實 Ray Serve（docs/router.md 第 9 節）
research/directions.md        加深專案的方向（分散式系統的角度）與前作比較
docs/research_log.md          研究紀錄（各階段的檢查與結果）
results/                      實驗結果（只有 results/smoke/ 進版控）
```

## 部署前的注意事項

- 這是**共用的正式叢集**，kubeconfig 是 admin 權限。部署前先取得管理者同意並約好時段。
- 只在 `heteroserve` namespace 內操作。**KubeRay operator 要由管理者安裝**（CRD 是叢集層級的資源）；其他叢集層級設定不動。
- kubectl 在正式機（CTAI-MainServer）上執行；本 repo 需要先複製到正式機，或在正式機上 `git clone`。
- 實驗結束後清除：`kubectl delete ns heteroserve`。

## 第 1 步：冒煙測試（一個指令）

要回答三件事：
- **A**：vLLM 0.29 能不能在 5060（sm_120）與 4090（driver 550）上跑；
- **B**：HAMi 把一張 4090 切 3 份時，每份容器內看到的顯存是不是約 8106 MiB；
- **C**：NetworkPolicy 有沒有真的擋掉其他 namespace 的連線（要叢集的 CNI 支援）。

```bash
# 先取得管理者同意。PROBE_NS = 可以建立暫時 pod 的另一個 namespace（測 C 用；不給就跳過 C）
PROBE_NS=default scripts/smoke_all.sh
```

- 依序建立 namespace、NetworkPolicy、5060 與 4090 整張卡的 pod，再把 4090 換成 3 個切片（free 模式）。
  結束時（包括中途失敗）刪掉所有測試 pod；`KEEP=1` 則保留。
- C 會在 `heteroserve` 與 `PROBE_NS` 各開一個暫時的 curl pod（`curlimages/curl:8.22.0`）。
  - 同 namespace 要連得到 vLLM（正向對照）；`PROBE_NS` 要連不到 vLLM、但連得到 API server。
  - 對照不成立時結果是「無法判斷」，不會誤判成通過。
- 結果在 `results/smoke/<UTC 時間>/`：`run.log`（指令、時間、git commit、全部輸出）與每個 pod 一個 JSON。
  - JSON 記錄 GPU 型號、driver、顯存、vLLM 版本、`num_gpu_blocks`。
  - 不記錄節點名稱、IP、GPU UUID；`run.log` 裡的 IP 與節點名稱會換成 `<ip>`、`<node>`。
  - 最後自動跑 `scripts/check_no_cluster_info.sh`，通過才 commit：`git add results/smoke/<時間>`。
- 約 20–40 分鐘，大多花在第一次拉映像（約 11 GB）與下載模型。
- 跑完就有 P5（切片的 KV 容量）的資料：`python analysis/estimate.py p5 --whole ... --slices ...`（指令會印在最後）。

只檢查一個 pod：`EXPECT_MEM_MIB=8151 scripts/smoke_check.sh vllm-smoke-5060`。
手動部署：`scripts/render_smoke.sh`、`scripts/render_slices.sh` 產生 YAML 到 `k8s/smoke/rendered/`，再 `kubectl apply`。

### vLLM 映像選擇（2026-11-20 調查，2026-11-23 改預設）

| 映像 | CUDA | 需要的 driver | 5060（595） | 4090（550） |
|---|---|---|---|---|
| `v0.34.0`（latest） | 13.0.2 | ≥ 580 | ✅ | ❌ CUDA 13 無法在 550 上執行 |
| `v0.32.0-x86_64-cu129` | 12.9.1 | ≥ 525（minor version compat） | ✅ | ⚠️ 要設 `NVIDIA_DISABLE_REQUIRE=true` |
| **`v0.29.0-x86_64-cu129`**（預設） | 12.9 | ≥ 525（minor version compat） | ✅ | ⚠️ 同上 |

- **為什麼改成 v0.29.0**：主體是 KubeRay + Ray Serve LLM，而 `ray[llm]==2.60.0`（目前最新的 Ray）綁定 `vllm==0.29.0`
  （ray `python/setup.py`、`python/requirements/llm/llm-requirements.txt`）。profiling 與服務要用同一版 vLLM，
  量到的數字才能拿來預測服務時的行為。v0.29.0 同樣支援 `return_token_ids`、`/version` 與 `sweep.py` 用到的指標。
- **為什麼改成 Qwen2.5-1.5B**：`analysis/kv_capacity.py` 估算 3B BF16 在 5060 上幾乎沒有 KV 空間（見 docs/research_log.md）。
- v0.29.0 與 v0.32.0 的 Dockerfile `torch_cuda_arch_list` 都是 `7.5 8.0 8.6 8.9 9.0 10.0 11.0 12.0`。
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
  --concurrency 1,4,16,64,128 --rounds 8 \
  --out results/profile_rtx5060.csv
```

4090 同樣跑一次（`--gpu rtx4090`，port 18001）。兩份 CSV 用來擬合各 GPU 的
prefill / decode throughput 與負載下的退化曲線（計畫書 4.3 節）。

每次執行產生三個檔：每筆請求的 CSV、每個組合的 `_points.csv`（KV 使用率、preemption 等 server 端指標）、
`_meta.json`（指令、時間、vLLM 版本、`num_gpu_blocks`）。分析只用 `phase=steady` 的請求。
改動 `sweep.py` 後先跑自我檢查（假 server，約 3 秒）：`python profiling/test_sweep.py`。

分析（`docs/model_v2_nu.md` 第 4 節的 ν̂ 與 P1）：

```bash
python analysis/estimate.py nu results/profile_rtx5060.csv   # 各 (in, out) 的 ν̂；標「未飽和」要加並發數再量
python analysis/estimate.py p1 results/profile_rtx5060.csv   # KV 轉折點的預測與判定
python analysis/estimate.py p2 results/profile_rtx5060.csv results/profile_rtx4090.csv \
  --trace data/AzureLLMInferenceTrace_conv.csv
# 有補量的掃描時用逗號接在原本的後面，例如 4090.csv,4090_extra.csv（後面的檔案有的類別整個取代前面的，D17）
```

`estimate.py` 開頭的 D1–D13 是第 4 節沒寫明、在看到資料前定下來的細節，之後不改。改動後跑 `python analysis/test_estimate.py`。

## 叢集內 profiling（建議，取代 port-forward）

`port-forward` 的流量會經過 API server 與 control plane 到 GPU 節點的跨網路連線：TTFT 會多算一段網路延遲，
高並發時也會加重平台共用的 control plane 負擔。`scripts/profile_incluster.sh` 改在 `heteroserve` namespace
起一個負載 pod（`k8s/profiling/loadgen-pod.yaml.tmpl`，不要求 GPU），透過 Service 直接連被測的 vLLM pod，
跑完把結果複製到 `results/profiling/<RUN_ID>/`，再刪掉負載 pod 與 Service。

```bash
# 先起被測的 vLLM pod（避開別人在用的節點；2026-11-24 node-28 有 comfyui、node-2 有平台訓練工作）
NODE_5060=worker-node-29-rtx5060 scripts/render_smoke.sh
kubectl apply -f k8s/smoke/rendered/vllm-smoke-5060.yaml

# closed-loop 掃描（SWEEP_ARGS 預設 = 上面第 2 步的參數）
TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=sweep scripts/profile_incluster.sh

# open-loop trace 重播（trace 放進 ConfigMap、掛在 /data）
TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=loadgen TRACE=data/AzureLLMInferenceTrace_conv.csv \
  LOADGEN_ARGS="--trace /data/AzureLLMInferenceTrace_conv.csv --speed 0.5 --duration 600" \
  scripts/profile_incluster.sh
```

- 長時間的實驗在 tmux 裡跑；腳本每 5 分鐘印一次進度，結束或中斷時都會先複製結果再清除。
- `LOADGEN_NODE` 預設跟被測 pod 同一台：2026-11-24 實測同節點 pod 互連正常，但**跨節點連 pod IP 不通**（Service、DNS、API server、對外網路都正常）。負載 pod 只用 2–4 CPU。
- `DRY_RUN=1` 只產生 YAML 到 `k8s/profiling/rendered/`，可以在本機用 `scripts/validate_manifests.py` 檢查。
- 負載 pod 映像 `python:3.12.15-slim-bookworm`，啟動時 `pip install aiohttp==3.14.5`（節點要能連 PyPI）。
- 程式碼用 ConfigMap 放進 pod，所以跑的是正式機上這份 repo 目前的 `sweep.py` / `loadgen.py`；git commit 記在 `run.log`。

## 開迴路負載（量 SLO 容量、比較路由器）

```bash
scripts/fetch_azure_trace.sh        # data/AzureLLMInferenceTrace_{conv,code}.csv
python profiling/loadgen.py --url http://localhost:18000 --gpu rtx5060 \
  --trace data/AzureLLMInferenceTrace_conv.csv --speed 0.5 --duration 600 \
  --out results/conv_5060.csv
```

`--speed` 調整到達率（trace 原始平均 5.53 req/s）。in+out 超過 `--max-model-len` 的請求會截短輸入，筆數記在 `_meta.json`。
每筆請求記錄 `lag_s`（實際送出比排定晚多少）。結果有效的條件：`lag_s` 的 p99 ≤ 0.1 秒（否則 client 跟不上），
而且除了逾時以外沒有失敗的請求。無效的結果要重跑。

看一次 open-loop 的結果（有效性、積壓斜率與穩定判定、飽和完成率、SLO 達成率）：
`python analysis/estimate.py run results/poisson_5060.csv --ttft T --tpot T --alpha A`

## 第 3 步：HAMi 切片比較（docs/model_v2_nu.md 第 7 節；結論見 docs/model.md 第 7 節）

把一張 4090 切成 K 份，每份一個 vLLM，跟整張 4090、實體 5060 比較。K=3 時每份約 8106 MiB，跟 5060 的 8151 MiB 相近。

```bash
K=3 MODE=free   scripts/render_slices.sh   # gpucores=0：不限算力，靠 time-slicing 搶
K=3 MODE=capped scripts/render_slices.sh   # gpucores=33：HAMi-core 節流
python scripts/validate_manifests.py       # 不連叢集先檢查 YAML
```

一次只部署一組（free 或 capped），而且那張 4090 上不能有其他 pod。要量的東西：
- **P5（KV 浪費）**：第 1 步的 `smoke_all.sh` 已經量到（每個 pod 的 JSON 裡的 `num_gpu_blocks`）。
- **P6（throughput）**：每片各開一個 `loadgen.py`，同時送 2 倍容量的 Poisson 負載
  （`--rate ... --classes 128:1024` 與 `--classes 3072:64` 各一次），取第 60–240 秒的完成率加總。
- **P7（隔離）**：第 1 片跑 `sweep.py --in-lens 128 --out-lens 512 --concurrency 1`，
  先在其他片閒置時跑一次，再在其他片用 `loadgen.py` 滿載時跑一次。

## 路由器（docs/router.md）

```bash
uv pip install --python .venv/bin/python "ray[serve]==2.60.0"
python analysis/test_routesim.py        # 模擬器：各路由器的穩定門檻跟理論一致（約 6 秒）
python serving/test_hetero_router.py    # 本機 Ray Serve + 假 replica：SB 路由器的端對端檢查（約 25 秒）
python serving/test_policy.py           # 第二階段的策略：溢流、token 級 P2C、2.3 A/B、閘門、preemption 回饋、快照合併、分桶（< 1 秒）
python analysis/test_fleet_report.py    # 報表：多輪對話的分桶、2.3 的 sticky 比例、前綴快取命中率（< 1 秒）
python serving/test_fake_vllm.py        # vLLM 模擬器：新舊排程逐步一樣、延遲跟參數一致、搶佔後 token 不重複（約 2 秒）
python analysis/twin.py selfcheck       # twin：每筆 TTFT/TPOT = θ·ΔG + o、c=1 跟手算一樣（約 1 秒）
python analysis/twin.py calibrate && python analysis/twin.py heldout && python analysis/twin.py replay \
  && python analysis/twin.py capacity   # docs/twin.md 的 T1–T4（共約 3 分鐘，8 核）
python analysis/test_capacity.py        # 第一階段工具 + 超載時 hetero 不漏請求（約 10 秒）
python analysis/multirouter_sim.py      # 多路由器的模擬，docs/router.md 11.1 的表（約 20 秒）

# sweep 的 ν̂ → 分流設定（卡型名要等於 replica 回報的 "gpu"）；同時印出 Λ_thr、Λ_pool、Λ_P2C 與 R-P1 能不能區分
python analysis/estimate.py fractions --sweep 5060=results/profile_rtx5060.csv 4090=results/profile_rtx4090.csv \
    --n 5060=12 4090=3 --mix 3072x64=1 128x1024=1 --out results/router.json

# 模擬器的快取模型 vs 真實的 Ray Serve 路由器（docs/router.md 第 9 節；每個設定約 6 分鐘，跑的時候不要開其他重的程式）
python serving/stale_exp.py predict --out results/routing_mock/pred.json
python serving/stale_exp.py run --R 8 --ttl 10 --out results/routing_mock/R8_T10.json
python serving/stale_exp.py check results/routing_mock/pred.json results/routing_mock/R*_T*.json
```

- SB 路由器不能加 `FIFOMixin`（會把選好的 replica 交給別的請求），也不加 `LocalityMixin`（就近優先會蓋過依類別選的卡型）。
- replica 要實作 `record_replica_metadata()` 回傳 `{"gpu": 卡型}`。
- 改路由器的快取期限（`RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S`）要在 Ray 啟動前設在環境裡（KubeRay：Ray pod 的容器環境變數）；只設在 deployment 的 `runtime_env` 不會生效（docs/router.md 第 9 節）。
- 分流比例由 `estimate.py fractions` 用 LP 在量到的 ν̂ 上算出（同一個輸入格點的輸出先合併，推論 1）；輸出 JSON 的 `request_router_kwargs` 直接給 `RequestRouterConfig`。

## 第 4 步：KubeRay

```bash
# 管理者安裝 KubeRay operator（v1.7.3）後：
podman build --platform linux/amd64 -t <registry>/heteroserve-ray:2.60.0-vllm0.29.0-cu129 k8s/kuberay
# 改 k8s/kuberay/raycluster.yaml 的 image，然後
python scripts/validate_manifests.py
kubectl apply -f k8s/kuberay/raycluster.yaml
```

- 三種 worker group：`gpu-5060`、`gpu-4090`（整張）、`gpu-4090-slice`（切 3 份）。卡型由 HAMi 的
  `nvidia.com/use-gputype` annotation 選擇，Ray 端用邏輯資源 `gpu_5060` / `gpu_4090` / `gpu_4090_slice` 區分。
- `gpu-4090` 和 `gpu-4090-slice` 用同樣 3 張卡，一次只開一組。
- **安全**：Ray 的 dashboard / Jobs API 預設不認證，連得到就能執行任意程式。manifest 開了 KubeRay 的
  token 認證（`authOptions.mode: token`）和 NetworkPolicy（`DenyAllIngress`，只允許同一個 RayCluster 的 pod 互連）。
  從叢集外一律用 port-forward：
  ```bash
  kubectl -n heteroserve port-forward svc/heteroserve-head-svc 8265:8265 8000:8000
  export RAY_AUTH_MODE=token
  export RAY_AUTH_TOKEN="$(kubectl -n heteroserve get secret heteroserve -o jsonpath='{.data.auth_token}' | base64 -d)"
  ray job submit --address http://127.0.0.1:8265 -- python -c 'import ray; print(ray.cluster_resources())'
  ```
  token 只放在環境變數，不要寫進檔案或 commit。部署後要確認 NetworkPolicy 有效：從另一個 namespace 的 pod 連 head 的 8265 應該連不上。

## 下一步

- Ray Serve LLM 的 deployment：每種卡一個 deployment，`ray_actor_options.resources` 指定卡型
- 路由器比較：round-robin、Ray Serve 預設 P2C、依輸入長度的門檻規則（docs/model_v2_nu.md 推論 1），對照 Λ_RR ≤ Λ_pool ≤ Λ_thr
- 要決定：SLO 門檻（T_TTFT、T_TPOT、α），在量 SLO 容量之前定好

## Q4：Ray Serve 本身的延遲

在正式機上：`NODE=<5060 節點名稱> GPU=rtx5060 scripts/q4_ray_overhead.sh`。依序起「直接 vLLM」與「Ray Serve LLM」兩個 pod（同一張卡），各跑 c=1、每個輸入區間 200 筆。

## GPU 功耗

在正式機上：`python3 analysis/gpu_power.py --csv results/profiling/<run>/profile_<gpu>.csv --uuid <GPU UUID>`（UUID 從被測 pod 的 `nvidia-smi --query-gpu=uuid` 讀；只做 Prometheus 唯讀查詢）。
