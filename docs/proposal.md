# HeteroServe：異質 GPU 叢集上具 SLO 感知的 LLM 推論排程

**專題計畫書（Proposal）草稿**
實驗平台：AI Maker Kubernetes 叢集（實際可用 12 × RTX 5060、3 × RTX 4090）
日期：2026-11-14（硬體資訊於同日以唯讀方式在正式機確認）

---

## 1. 摘要

大型語言模型（LLM）的線上推論服務通常以延遲類 SLO 衡量品質，例如首 token 延遲（TTFT）與每 token 輸出延遲（TPOT）。實際部署的叢集常由不同世代、不同等級的 GPU 組成，但常見的路由策略（Round-Robin、Power-of-Two-Choices（P2C）、固定的 GPU affinity）大多不會同時考慮 **GPU 異質性**、**請求的 token 長度**與 **即時排隊狀態**，因此高負載時容易出現某一種 GPU 嚴重壅塞、SLO 大量違反的情形。

本專題提出 **HeteroServe**：建構在 Ray Serve + vLLM 之上的 SLO 感知排程器。核心元件是 **Runtime Queue & Capacity Estimator**，它對每個候選 replica 估計「這筆請求送過去要等多久、還放不放得下、最後能不能在 SLO 內完成」，並進一步預測 **SLO 違反機率**，讓排程器選擇違約風險最低、資源使用最合理的 replica。我們會在 AI Maker 叢集的 12 張 RTX 5060 與 3 張 RTX 4090 上實測，以 **Goodput（符合 SLO 的有效吞吐量）** 為主要指標，並以 ablation study 量化每個元件的貢獻。

---

## 2. 研究動機

### 2.1 只看 GPU 型號不夠

以靜態 GPU-affinity 為例：把小模型請求固定送到 RTX 5060。若 5060 pool 已經嚴重排隊，而 4090 上也部署了同一個模型，那麼把新請求改送 4090 反而比較可能達成 SLO。排程器需要知道的不只是「GPU 是什麼型號」，還有「它現在多忙」以及「新請求進來會受多大影響」。

**示意情境**（以下排隊量與利用率是假設，不是實測值）：

| 指標 | RTX 5060 Pool | RTX 4090 Pool |
|---|---|---|
| GPU 數量 | 12 | 3 |
| 每張 VRAM | 8 GB | 24 GB |
| 排隊請求 | 40 | 8 |
| GPU 利用率 | 90% | 45% |
| 可用 replicas | 12 | 3 |

### 2.2 LLM 的排隊比一般 Web Server 複雜

1. **兩層排隊**：請求先在 Ray Serve router 等待分派給 replica，進入 replica 後又在 vLLM scheduler 裡等待執行。兩者的成因與動態都不同，不能合併成一條 queue。
2. **Continuous Batching**：vLLM 在同一張 GPU 上同時服務多筆請求，請求之間會透過 KV Cache 容量與 prefill/decode token 數互相影響。
3. **請求成本差很多**：只看排隊「筆數」可能誤判。示意如下：

| | GPU A | GPU B |
|---|---|---|
| 排隊請求數 | 2 | 5 |
| 等待中的 prompt tokens | 8,000 | 1,500 |
| GPU 利用率 | 60% | 75% |

只看 queue length 會選 A，但 A 前面的兩筆請求很長，B 反而可能較早產生第一個 token。

### 2.3 與現有方法的差異

Ray Serve 現有的 KV/prefix-aware router 已經會考慮 token load 與 cache locality，所以本專題的新意**不是**「第一次用 token 數做排隊估計」，而是：

- **跨異質 GPU**、以實測**校準**的延遲與等待時間模型；
- 從預測平均延遲進一步做 **SLO 違反機率** 的預測，並以違約風險作為排程目標；
- 在真實異質叢集上做系統性 ablation，回答「Queue Model 在什麼負載下、讓 Goodput 提升多少」。

---

## 3. 研究問題

- **RQ1**：在 RTX 5060 / 4090 異質叢集上，用 token 加權的排隊模型預測 TTFT，準確度比單純用請求數高多少？
- **RQ2**：把預測延遲改成 SLO 違反機率（風險）之後，排程能不能進一步提升 Goodput、降低尾延遲？
- **RQ3**：各元件（GPU 感知、token 加權排隊、風險估計）分別帶來多少貢獻？在什麼負載與請求長度分佈下最有價值？

---

## 4. 系統架構

```
                 ┌──────────────────────────────────────────────┐
 Incoming        │        SLO-Aware Scheduling Policy Engine     │
 Request ──────▶ │                                              │
 (prompt, SLO)   │  ① GPU-Specific Latency Predictor            │
                 │  ② Runtime Queue & Capacity Estimator        │
                 │  ③ SLO Feasibility / Risk Checker            │
                 │  ④ Replica Selector                          │
                 └───────────────┬──────────────────────────────┘
                                 │ route
              ┌──────────────────┴───────────────────┐
              ▼                                      ▼
     RTX 5060 Pool (12 replicas)            RTX 4090 Pool (3 replicas)
     Ray Serve replica + vLLM               Ray Serve replica + vLLM
              │                                      │
              └────── 狀態回報（Ray Actor / router-local cache）──────┘
                                 │
                       Prometheus + nvidia-gpu-exporter（紀錄與離線評估）
```

### 4.1 模組分工

| 模組 | 回答的問題 |
|---|---|
| GPU-Specific Latency Predictor | 這筆請求在 5060 / 4090 上需要多少**執行時間**（prefill、decode）？ |
| Runtime Queue & Capacity Estimator | 這張 GPU 現在有多少工作、**還能不能接**、預計要**等多久**？ |
| SLO Feasibility / Risk Checker | 等待 + 執行是否符合 SLO？違約機率多高？ |
| Replica Selector | 在所有可行的 replica 中選哪一個？ |

Queue & Capacity Estimator 不是另一個排程器。它負責估計叢集目前的可用容量與預期等待時間，最後由 Policy Engine 做決策。

### 4.2 狀態變數

以下符號是本專題自行定義的建模變數，不是 Ray Serve 的官方 API 名稱。

| 符號 | 意義 | 說明 |
|---|---|---|
| $Q_g$ | Queue | GPU / pool $g$ 的等待工作量（分成 router 層與 engine 層） |
| $U_g$ | Utilization | GPU $g$ 的運算使用率 |
| $M_g$ | Memory / KV Cache | GPU $g$ 剩餘的記憶體與 KV Cache 容量 |
| $R_g$ | Active Replicas | pool $g$ 可用的 serving replicas 數 |

### 4.3 預測模型

對請求 $i$、GPU 類型 $g$、replica $r$：

**等待時間估計**

$$
\hat{W}_{g,r} = f\left(Q^{\text{router}}_{g,r},\ Q^{\text{engine}}_{g,r},\ L_{\text{in}},\ L_{\text{out}},\ KV_{g,r},\ U_{g,r}\right)
$$

**TTFT 估計**

$$
\widehat{\text{TTFT}}_{i,g,r} = \hat{W}_{g,r} + \hat{T}_{\text{prefill},i,g,r}
$$

**SLO 違反風險（V3）**

$$
\hat{p}_{i,g,r} = P\left(\text{TTFT}_i > D_i^{\text{TTFT}} \mid x_i, s_{g,r}\right)
$$

其中 $x_i$ 是請求特徵（輸入長度、預測輸出長度、SLO），$s_{g,r}$ 是 replica 的即時狀態。TPOT 也用同樣方式處理。

所有參數（各 GPU 的 prefill/decode throughput、KV Cache 上限、batch 互相干擾的程度）都**必須用 5060 / 4090 的實測 benchmark 校準**，不能只從規格表推算。

### 4.4 決策流程範例

> 請求：prompt = 2,048 tokens，TTFT SLO = 2 秒
>
> | Replica | 預測 TTFT | 判定 |
> |---|---|---|
> | RTX 5060 | 3.1 s | 不符 SLO |
> | RTX 4090 | 1.4 s | 符合 SLO |
>
> → 路由到 RTX 4090
>
> （以上是示範數字，不是實測。實際系統還要檢查模型是否已載入、剩餘 KV Cache 容量以及 TPOT SLO。）

---

## 5. Queue Model 的三階段設計

| 版本 | 定位 | 內容 |
|---|---|---|
| **V1 Request-count model** | Baseline | 只看排隊請求數與 GPU 型號 |
| **V2 Token-weighted model** | 核心實作 | 加入 prompt tokens、預測的 output tokens、各 GPU 的 prefill/decode throughput、KV Cache 容量 |
| **V3 Calibrated SLO risk model** | 研究延伸 | 預測延遲**分佈**與 SLO 違反機率，排程時把違約風險壓低 |

V3 的意義：serving latency 本身有變異，預測平均 TTFT = 1.8 秒，不代表面對 2 秒 SLO 時真的可靠。V3 預計先用簡單可解釋的方法（例如 quantile regression，或對殘差分佈做校準），並用 reliability diagram / ECE 檢查校準品質，不一開始就用太複雜的 ML 模型。

---

## 6. 實作規劃

### 6.1 叢集現況（2026-11-14 唯讀檢查結果）

AI Maker 的 GPU 資源是一個由正式機（CTAI-MainServer）管理的 **Kubernetes 叢集**（v1.29），每個 GPU 節點有 1 張實體 GPU，所有節點都在 192.168.10.x 同一個網段。

| 類型 | 可用數量 | 節點 | 單卡 VRAM | Driver |
|---|---|---|---|---|
| RTX 5060 | **12** | worker-node-28 ~ 39 | 8 GB（8151 MiB） | 595.99.02 |
| RTX 4090 | **3** | worker-node-2、10、11 | 24 GB（24564 MiB） | 550.144.03 |

- 其他 4090 節點目前無法使用：worker-node-26 狀態 Ready，但 device plugin 異常，可用 GPU 為 0；worker-node-24、25、4090 與 vastai-01~03 都是 NotReady。
- **GPU 共享機制**：叢集使用 **HAMi 2.9** 做 GPU 虛擬化，每張實體卡對外顯示為 8 個 `nvidia.com/gpu`，並透過 `libvgpu.so` 攔截 CUDA 呼叫來限制顯存。
- **現有服務**：叢集裝有 Knative、KServe、Istio，但**沒有 Ray / KubeRay**。
- **監控**：正式機上已有 Prometheus（job `nvidia-gpu-exporter`，提供 `nvidia_smi_*` 指標），但沒有 DCGM Exporter。
- **負載**：過去 7 天 GPU 平均使用率約 0%，顯存最多只用到約 6.5 GB，安排實驗時段的空間很大。
- **既有映像**：5060 節點上已有 `pytorch/pytorch:2.7.1-cuda12.8` 映像，Blackwell（sm_120）所需的 CUDA 12.8 環境可用。

### 6.2 硬體與軟體

- **硬體**：12 × RTX 5060（8 GB）＋ 3 × RTX 4090（24 GB），每節點 1 張
- **部署方式**：在獨立的 Kubernetes namespace（例如 `heteroserve`）中，用一般 Pod 自建 Ray head 與 worker，每張 GPU 一個 worker；**不安裝 KubeRay operator，不改動叢集層級的設定**
- **GPU 獨佔**：vLLM 會依 `gpu_memory_utilization` 預先配置顯存，跟 HAMi 的顯存切分可能衝突，因此每個 vLLM pod 必須獨佔整張卡（例如設定 `nvidia.com/gpumem-percentage: 100`），並在第 1–2 週實測相容性
- **軟體**：Ray Serve（自訂 request router）、vLLM、Prometheus；GPU 指標優先使用既有的 nvidia-gpu-exporter，必要時在自己的 namespace 內另外部署 DCGM Exporter
- **版本**：開工時固定 Ray / vLLM / CUDA 版本並記錄在 repo 中；vLLM 映像要確認有支援 sm_120（RTX 5060）
- **使用規範**：這是共用的正式叢集，實驗前先告知管理者並預約時段；所有資源都放在專用 namespace，實驗結束後清除

### 6.3 模型選擇限制

RTX 5060 只有 8 GB VRAM，要讓同一個模型能同時部署在兩種 GPU 上（才有跨 pool 路由的空間），模型必須能塞進 8 GB 並留下足夠 KV Cache。候選：

- 約 3B 參數的 FP16/BF16 模型
- 約 7–8B 參數的 INT4（AWQ/GPTQ）量化模型

另外可以設計一個「只有 4090 放得下」的大模型情境，用來測試容量限制（$M_g$）對排程的影響。

### 6.4 遙測來源

| 需要的資料 | 可能的來源 |
|---|---|
| Router 等待請求 | `ray_serve_deployment_queued_queries` |
| Replica 進行中請求 | `ray_serve_num_ongoing_requests_at_replicas` |
| vLLM 排隊請求 | `vllm:num_requests_waiting` |
| vLLM 執行中請求 | `vllm:num_requests_running` |
| KV Cache 使用率 | `vllm:kv_cache_usage_perc` |
| GPU 利用率 / VRAM | 叢集既有的 nvidia-gpu-exporter（`nvidia_smi_*`）；需要更細的指標時再自行部署 DCGM Exporter |
| TTFT、TPOT | vLLM latency metrics |

> ⚠️ Metric 名稱與 label 會隨版本變動，實作時要用固定版本實際確認匯出內容。

**設計原則**：Prometheus 適合收集與儲存遙測，但不適合每次路由都去查詢。路由用的即時狀態由各 replica 透過 **Ray Actor 或 router-local cache** 定期回報與同步；Prometheus 只負責紀錄與離線評估。

### 6.5 工作負載

- 請求長度分佈：使用公開對話資料集（例如 ShareGPT 類型）的真實 prompt / output 長度，另外加上合成的短 / 長混合負載
- 到達過程：Poisson 到達，並加入突發流量（bursty）情境
- SLO 設定：多組 TTFT / TPOT SLO 等級（嚴格 / 寬鬆），也可以混合不同 SLO 類別的請求

---

## 7. 實驗設計與評估

### 7.1 Ablation

| 設定 | 說明 |
|---|---|
| P2C | Ray Serve 預設風格的 Power-of-Two-Choices |
| P2C + GPU awareness | 加入 GPU 型號 / 速度權重 |
| P2C + token-weighted queue | 加入 V2 Queue Model |
| **HeteroServe (full)** | V2 + V3 SLO 風險估計 + Feasibility Check |

另外和 Round-Robin、靜態 GPU-affinity 以及 Ray Serve 現有的 KV/prefix-aware router 比較（若版本有支援）。

### 7.2 評估指標

- **主要指標**：Goodput（每秒符合 SLO 的請求數）、SLO attainment rate
- **延遲**：TTFT / TPOT 的 P50、P95、P99
- **預測品質**：TTFT 預測的 MAE / MAPE（V1 vs. V2）；風險預測的校準度（reliability diagram、ECE、Brier score）
- **系統開銷**：每筆請求的排程決策延遲、狀態同步頻率對準確度的影響
- **資源**：各 pool 的利用率與負載平衡程度

### 7.3 實驗變因

- 請求到達率（從低負載掃到超過叢集容量）
- 輸入 / 輸出長度分佈（短、長、混合）
- SLO 嚴格程度
- 狀態同步間隔（staleness 敏感度）
- Pool 配比：4090 只有 3 張，兩種 GPU 的數量偏差很大，因此另外測試只用部分 5060 的配置（例如 3、6、12 張 5060 搭配 3 張 4090），觀察異質比例的影響

---

## 8. 預期貢獻

1. 一個在異質 GPU（RTX 5060 / 4090）上用實測校準的 **Runtime Queue & Capacity Estimator**，明確區分 router 層與 engine 層的排隊。
2. 從平均延遲預測延伸到 **SLO 違反機率** 的排程策略，並驗證它的校準品質。
3. 在真實的 15 張 GPU 異質叢集（12 × 5060 + 3 × 4090）上做系統性 ablation，量化各元件對 Goodput 的貢獻，以及它們在什麼負載下最有效。
4. 一套可重現的 Ray Serve 自訂 router 實作與 benchmark 工具。

---

## 9. 時程規劃（暫定 16 週）

| 週次 | 工作項目 | 產出 |
|---|---|---|
| 1–2 | 環境建置：跟管理者協調並建立專用 namespace；**驗證 vLLM 在 HAMi 下的獨佔 GPU 設定**；用 Pod 自建 Ray；固定版本後在 5060 / 4090 部署同一個模型 | 可運作的 serving 叢集與 HAMi 相容性報告 |
| 3–4 | Profiling：各 GPU 的 prefill / decode throughput、batch 干擾、KV Cache 上限 | Benchmark 資料集與校準參數 |
| 5–6 | 遙測管線：replica 狀態回報（Ray Actor / cache）＋ Prometheus / nvidia-gpu-exporter | 即時狀態服務 |
| 7–8 | V1 / V2 Queue Model 與 TTFT 預測，離線評估預測誤差 | RQ1 結果 |
| 9–10 | 自訂 router：Feasibility Check + Replica Selector，接上 V2 | 可線上運作的 HeteroServe |
| 11–12 | V3 風險模型與校準 | RQ2 初步結果 |
| 13–14 | 完整 ablation 與負載掃描 | RQ3 結果 |
| 15–16 | 分析、撰寫報告 / 論文、準備 demo | 期末報告 |

---

## 10. 風險與因應

| 風險 | 因應方式 |
|---|---|
| **HAMi GPU 虛擬化與 vLLM 的顯存配置衝突**（最大的技術風險） | 第 1–2 週優先驗證；pod 設定獨佔整張卡；若仍然不相容，跟管理者協調把實驗節點暫時排除在 HAMi 之外 |
| 可用的 4090 只有 3 張，而且有多個 4090 節點長期 NotReady | 實驗設計以 3 張為準；加入 pool 配比實驗；若管理者修復 worker-node-26 等節點，再加做 4 張 4090 的實驗 |
| 共用正式叢集，而且是 admin 權限，誤操作會影響其他服務 | 只在專用 namespace 內操作；不安裝 operator、不改叢集層級設定；實驗前告知管理者 |
| 叢集沒有 KubeRay | 用一般 Pod 自建 Ray head / worker，不依賴 operator |
| 5060 VRAM 只有 8 GB，可用模型與 KV Cache 受限 | 用小模型或量化模型；把容量限制當成研究情境的一部分 |
| Ray / vLLM 版本更新導致 metric 或 API 改變 | 開工時鎖定版本，並把 metric 對應寫成 adapter 層 |
| 即時狀態過時（staleness）導致誤判 | 研究同步間隔的影響；預測時加入 in-flight 修正（已派送但尚未回報的請求） |
| 輸出長度事先未知 | 先用資料集統計分佈或簡單預測器，並在實驗中評估誤差的影響 |
| 叢集為共享資源，實驗可能受干擾 | 事先預約實驗時段；每組實驗重複多次並報告變異 |
| 排程器本身成為瓶頸 | 量測決策延遲；必要時採用分散式 router 或快取近似 |

---

## 11. 參考資料（待補）

- Ray Serve 文件：request router、autoscaling、metrics
- vLLM 文件：continuous batching、PagedAttention、metrics
- LLM serving 排程相關研究（例如 SLO-aware serving、prefill/decode disaggregation、異質 GPU serving 等）

> 引用的文獻與版本號在正式提交前要逐一查證。
