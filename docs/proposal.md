# HeteroServe：消費級異質 GPU 叢集上的 LLM 推論 —— 實測、路由與容量

**專題計畫書（Proposal）v2**
實驗平台：AI Maker Kubernetes 叢集（實際可用 12 × RTX 5060 8 GB、3 × RTX 4090 24 GB）
日期：2026-11-20

> v2 修改說明：本專題不以發表為目標，也沒有現成的使用者流量。因此從「先提出新排程演算法」改成「**先量測、先用現成工具、只做數據證明需要的部分**」。原本的 Queue Model / SLO 風險模型保留為第三階段的候選，是否要做由前兩階段的數據決定。文獻調查見 [research/literature_survey.md](../research/literature_survey.md)。

---

## 1. 摘要

AI Maker 叢集有 12 張 RTX 5060（8 GB）與 3 張 RTX 4090（24 GB），過去一週幾乎沒有被使用。這種「大量小顯存消費級卡 + 少量大卡」的組合，跟現有 LLM serving 研究常用的資料中心 GPU 很不一樣，但這類叢集在學校與實驗室其實很常見。

本專題要回答三個實際的問題：

1. **這些卡能做什麼？** 5060 / 4090 各自適合跑哪些模型、能承受多少負載、瓶頸是算力還是顯存（KV Cache）？
2. **現成的路由夠不夠？** Ray Serve 內建的 P2C、PrefixCacheAffinityRouter，在這種異質叢集上跟理想路由差多少？差在哪種負載？
3. **差距值得補嗎？** 只有在第 2 點量出明顯差距時，才實作針對性的路由策略（例如以 KV 容量或 prompt 長度為主的路由），並量化改善幅度。

主要產出是：一份可重現的**容量與效能報告**、一套能在叢集上一鍵部署的**異質 LLM 服務**，以及一套**路由器比較 benchmark**。

---

## 2. 為什麼這樣做

- **沒有真實流量**：負載只能用公開資料集模擬。這種情況下，在合成負載上把複雜的預測模型調到最好，實際意義有限；比較有價值的是建立「這類硬體的行為」的可靠知識，以及可重複使用的工具。
- **既有工作已經涵蓋很多想法**：Lodestar、GoodServe、AIBrix 的 SLO routing、QUARTZ 等都已經在做「異質 GPU / 延遲預測 / SLO 路由」（見文獻調查）。與其重做，不如先用現成方法量出它們在這個叢集上的表現。
- **最簡單的方法可能就夠了**：如果 5060 的瓶頸是 KV Cache 容量，那「依 prompt 長度分流」這種簡單規則可能就拿到大部分的好處。這要先量才知道。

---

## 3. 研究問題

- **Q1（容量）**：在 8 GB 與 24 GB 的卡上，同一個模型的 TTFT、TPOT、最大並發數、throughput 如何隨 prompt 長度與並發數變化？5060 在什麼條件下從「算力受限」變成「KV 容量受限」？
- **Q2（現成路由的差距）**：在模擬負載下，現成路由器的 goodput（符合 SLO 的吞吐量）與 oracle / 理想路由差多少？差距集中在哪些負載區間（長 prompt 比例、到達率、突發）？
- **Q3（針對性改善）**：若 Q2 有明顯差距，一個以 Q1 的量測結果為基礎的簡單路由策略，能補回多少？還需不需要更複雜的模型（等待時間預測、違約機率）？

---

## 4. 叢集現況（2026-11-14 唯讀檢查）

| 類型 | 可用數量 | 節點 | 單卡 VRAM | Driver |
|---|---|---|---|---|
| RTX 5060 | **12** | worker-node-28 ~ 39 | 8 GB（8151 MiB） | 595.99.02 |
| RTX 4090 | **3** | worker-node-2、10、11 | 24 GB（24564 MiB） | 550.144.03 |

- Kubernetes v1.29，由正式機（CTAI-MainServer）管理；每節點 1 張 GPU，同一網段 192.168.10.x。
- GPU 共享使用 **HAMi 2.9**（每張卡切成 8 份，以 `libvgpu.so` 限制顯存）。
- 有 Knative、KServe、Istio，**沒有 Ray / KubeRay**。
- 正式機有 Prometheus 與 nvidia-gpu-exporter（`nvidia_smi_*`），沒有 DCGM。
- 其他 4090 節點（worker-node-24、25、26、4090、vastai-01~03）目前無法使用。

詳細紀錄見 [research/env_check.md](../research/env_check.md)。

---

## 5. 三階段計畫

### 階段一：容量與效能特性（第 1–5 週）

**目標**：回答 Q1，產出容量報告。

1. **環境驗證（第 1–2 週）**
   - 跟管理者協調，建立專用 namespace `heteroserve`。
   - 找到能在 RTX 5060（sm_120）上執行的 vLLM 映像。社群回報官方映像曾出現 `no kernel image`，FlashAttention 不支援 sm_120，可能要改用 Triton attention。
   - 驗證 vLLM 在 HAMi 下能獨佔整張卡（`nvidia.com/gpumem-percentage: 100`）。
   - 工具：`k8s/smoke/`、`scripts/smoke_check.sh`。
2. **模型選擇（第 2–3 週）**
   - 候選：約 1.5B–3B 的 BF16 模型、7–8B 的 INT4（AWQ/GPTQ）模型。
   - 準則：放進 5060 後還要剩足夠的 KV Cache；兩種卡都部署同一個模型，才能跨卡路由。
3. **單卡 profiling（第 3–5 週）**
   - 掃描：輸入長度 128–4096、輸出長度 64–1024、並發數 1–64（`profiling/sweep.py`）。
   - 記錄：TTFT、TPOT、E2E 的 p50/p99、throughput、KV Cache 使用率、vLLM 排隊數、attention backend。
   - 分析：
     - 每張卡的 prefill / decode throughput
     - 5060 從算力受限轉為 KV 容量受限的轉折點
     - 每張卡的「SLO 內最大可承受負載」
     - 1 張 4090 約等於幾張 5060（依負載型態不同）

**產出**：容量報告（圖表 + 原始 CSV），以及每種卡的效能模型參數。

### 階段二：服務部署與現成路由比較（第 6–10 週）

**目標**：回答 Q2，產出一套可用的服務與 benchmark。

1. **部署（第 6–7 週）**
   - 用一般 Pod 自建 Ray head / worker（不安裝 KubeRay operator，不改叢集層級設定）。
   - Ray Serve + vLLM，每張 GPU 一個 replica，提供 OpenAI 相容 API。
   - 狀態收集：Ray Serve 與 vLLM 的 metrics 進 Prometheus。
2. **負載產生器（第 7–8 週）**
   - 請求長度：公開對話資料集（例如 ShareGPT 類）的真實長度分佈，另加長 prompt 比例較高的 RAG 型負載。
   - 到達：Poisson 與突發流量；到達率從低負載掃到超過叢集容量。
   - SLO：數組 TTFT / TPOT 門檻（嚴格 / 寬鬆）。
3. **路由器比較（第 8–10 週）**
   - Round-Robin
   - Ray Serve 預設 Power-of-Two-Choices
   - Ray Serve PrefixCacheAffinityRouter
   - 靜態分流（依 prompt 長度分到 5060 / 4090，門檻來自階段一）
   - **理想上界**：用階段一的效能模型做離線模擬，估計「事後知道一切」時的最佳 goodput，作為差距的參考

**產出**：可部署的服務（manifests + 說明）、路由器比較結果、差距分析（哪種負載差最多）。

### 階段三：針對性改善（第 11–15 週，視階段二結果決定）

依階段二的差距決定要做哪一項，**不預先承諾**：

| 階段二的發現 | 階段三要做的事 |
|---|---|
| 差距很小（現成路由已接近上界） | 不寫新 scheduler；改做服務的穩定性、自動擴縮、使用文件，並把容量報告寫完整 |
| 差距集中在長 prompt / KV 滿的時候 | 實作容量感知路由：依各 replica 的 KV 使用率與 prompt 長度決定能否接單 |
| 差距集中在負載波動 / 突發時 | 實作等待時間預測（原 V2：token 加權的排隊模型），路由到預測 TTFT 最小的 replica |
| 平均延遲預測準，但尾延遲仍常違約 | 才做原 V3：違約機率估計（quantile regression / conformal），並檢查校準品質 |

實作方式：Ray Serve 的 custom request router（Ray 2.49+，experimental API）。

### 第 16 週：整理

容量報告、benchmark 結果、部署說明、期末報告與 demo。

---

## 6. 評估指標

- **主要**：Goodput（每秒符合 TTFT 與 TPOT SLO 的請求數）、SLO 達成率
- **延遲**：TTFT / TPOT 的 p50、p95、p99
- **容量**：每張卡在 SLO 內的最大可承受到達率；5060 與 4090 的換算比例
- **路由開銷**：每筆請求的路由決策時間
- **預測品質**（若做階段三的預測）：TTFT 預測誤差（MAE / MAPE）；若做違約機率，則看校準（reliability diagram、Brier score）

---

## 7. 預期產出

1. **容量與效能報告**：RTX 5060 / 4090 跑 LLM 推論的實測特性，可直接回答「這個叢集能拿來做什麼」。
2. **可部署的異質 LLM 服務**：K8s manifests、Ray Serve 設定、部署與清除步驟。
3. **路由器比較 benchmark**：負載產生器、實驗腳本、結果，任何人都能在叢集上重跑。
4. **（視情況）針對性路由策略**：只在數據證明有差距時才做，並量化改善。

---

## 8. 風險與因應

| 風險 | 因應 |
|---|---|
| 官方 vLLM 映像不支援 RTX 5060（sm_120） | 第 1–2 週優先驗證；找社群映像或自行建置（CUDA ≥ 12.8、`TORCH_CUDA_ARCH_LIST=12.0`） |
| HAMi 與 vLLM 的顯存配置衝突 | pod 獨佔整張卡；仍不行就請管理者暫時把實驗節點排除在 HAMi 之外 |
| 5060 VRAM 太小，可用模型受限 | 小模型或量化模型；把容量限制本身當成量測重點 |
| 4090 只有 3 張，且多個 4090 節點長期 NotReady | 實驗以 3 張為準；另做 5060 數量比例實驗（3 / 6 / 12 張） |
| 共用正式叢集，又是 admin 權限 | 只在 `heteroserve` namespace 操作，不裝 operator、不改叢集設定；事先告知管理者；結束後刪除 namespace |
| 沒有真實流量，合成負載不一定代表實際使用 | 用多種長度分佈與到達模式做敏感度分析；結論標明適用的負載範圍 |
| 階段二發現現成路由已足夠 | 這也是有價值的結論；改把時間投入服務的可用性與報告 |

---

## 9. 時程總覽

| 週次 | 階段 | 工作 | 產出 |
|---|---|---|---|
| 1–2 | 一 | 協調資源；vLLM 映像與 HAMi 驗證 | 冒煙測試通過的單卡服務 |
| 2–3 | 一 | 模型選擇 | 選定的模型與理由 |
| 3–5 | 一 | 單卡 profiling 與分析 | **容量報告** |
| 6–7 | 二 | 自建 Ray + Ray Serve + vLLM 部署 | 可運作的 15 卡服務 |
| 7–8 | 二 | 負載產生器 | 可重現的 workload |
| 8–10 | 二 | 路由器比較與差距分析 | **路由 benchmark 結果** |
| 11–15 | 三 | 依差距做針對性改善（或強化服務） | 改善結果或服務文件 |
| 16 | — | 整理與報告 | 期末報告、demo |
