# 研究紀錄

依 research protocol 的階段與關卡記錄。每一項寫：檢查了什麼、數字、通過與否。後面的階段推翻前面時，回到那個階段修，不在後面打補丁。

---

## 2026-11-23 Phase 0：問題與貢獻（草稿，待團隊同意）

**問題**：一個已經固定的異質叢集（12 × RTX 5060 8 GB + 3 × RTX 4090 24 GB，K8s + HAMi），每張卡放一份完整的小模型，要回答三件事：
- 這些卡能承受多少線上推論負載；
- 該怎麼分流；
- 現成的路由器夠不夠。

答案給叢集管理者和實驗室使用者，用來決定要部署什麼、怎麼部署。

**貢獻的類別**：新的、經過驗證的理解（characterization），加上一個小的結構結果（定理 1）。

**貢獻聲明（草稿）**：

> 在 8 GB 與 24 GB 消費級卡組成的固定叢集上：
> 1. 事先預測並驗證 8 GB 卡從算力受限轉為 KV 容量受限的轉折點（P1，只用啟動時的 `num_gpu_blocks` 預測）；
> 2. 量出兩種卡的比較優勢如何隨請求長度變化（P2），並證明兩種卡時，最佳靜態分流就是依比較優勢切門檻（定理 1）；
> 3. 把現成路由器放進 $\Lambda_{\text{RR}} \le \Lambda_{\text{pool}} \le \Lambda_{\text{thr}}$ 的框架裡比較（引理 1、1b、3）；
> 4. 量化 HAMi GPU 切片（把 4090 切成接近 5060 大小的 vGPU）的代價：KV 浪費、throughput、隔離性；並驗證它只對「平均分配」的路由器有容量上的好處（引理 4、5）。

（2026-11-23 第 4 點是依使用者指示加入的：主體是 KubeRay，加上 HAMi 切片的比較。）

**和最接近的前作比較**（都已在 arXiv 確認存在，見 `research/literature_survey.md`）：
- **Demystifying**（arXiv 2502.00722, ICML '25）：解的是「租哪些卡」（硬體可選），用資料中心卡加 RTX 4090（已讀 HTML 版確認含 4090），沒有 8 GB 卡，也沒有區分靜態與動態路由。所以「用消費級卡」本身**不是**新意。
- **Mélange**（2404.14527）：用 ILP 決定 GPU 配置，屬於離線配置問題。
- **AIBrix**：依 profiling 結果做路由的工程系統，沒有做特性分析。

**關卡狀態**：**未通過**，等團隊（Ivan、vincentCH）確認方向。

## 2026-11-23 量測工具稽核（Phase 3 的一部分，先做是因為任何方向都要用）

依 vLLM v0.32.0 原始碼檢查 `profiling/sweep.py`：

| 發現 | 證據 | 處理 |
|---|---|---|
| text 為空的 chunk 被跳過，TTFT 偏大、TPOT 偏小 | `vllm/entrypoints/openai/completion/serving.py:373-379`：只要有 token_ids 就送 chunk，即使 text 為空。假 server（首 token 0.200 s、ITL 50 ms）上，原版量到 TTFT 0.256 s、TPOT 39 ms | 改用 `return_token_ids` 計數 |
| 請求數少於並發數時，並發數標錯 | README 的參數 32 筆 × c=64：最多同時 32 筆，CSV 卻標 64；假 server 上 c=4 的點只有 2 筆 | 請求數 = max(requests_per_point, rounds × c)，記錄 inflight 與 phase |
| 沒有 server 端指標與 metadata | 計畫書要求記錄 KV 使用率等，原版沒有 | `_points.csv`、`_meta.json` |
| 32 個樣本算 p99 | — | 改印 p50/p90 |

自我檢查：`profiling/test_sweep.py` 通過（約 3 秒）。**尚未在真實 vLLM 上驗證**，要等 smoke test。

## 2026-11-23 資料稽核：Azure LLM inference trace 2023

- 來源：官方 repo Azure/AzurePublicDataset（master），CC-BY，引用 Splitwise（ISCA '24）。sha256 寫死在 `scripts/fetch_azure_trace.sh`。
- **conv**：
  - 19366 筆，1 小時左右，平均 5.53 req/s。
  - 輸入 p50/p90/p99 = 1020/2734/4142，最大 14050；輸出 p50/p90/p99 = 129/424/601。
  - in+out ≤ 4096 的佔 91.7%。
  - 到達間隔的 CV 1.09（接近 Poisson）；最忙的 1 分鐘是平均的 1.53 倍。
- **code**：
  - 8819 筆，2.57 req/s。
  - 輸入 p50/p90 = 1469/5188，輸出 p50 = 13（prefill 重）。
  - in+out ≤ 4096 的佔 85.7%。
  - 間隔 CV 13.15，最忙的 1 分鐘是平均的 4.10 倍（非常突發）。
- **不一致**：官方說明寫收集日是 2023-11-11，但檔案時間戳是 2023-11-16。不影響使用（只用相對時間），引用時照實寫。
- **截短規則**（事先定好）：`loadgen.py` 把 in+out > max-model-len 的請求截短輸入、保留到達時間，筆數記在 meta。
  - max-model-len 4096 時，conv 會截短 8.3%，code 會截短 14.3%。
- 2024 一週版（code 0.69 GB、conv 1.14 GB）在官方 release 還下載得到，尚未稽核內容。

## 2026-11-23 選模型的估算（不是量測）

`analysis/kv_capacity.py`，util 0.85，其他開銷 O 分 0.5/1.0/1.5 GiB 三種：

| 模型 | 權重 | 5060 KV（O=0.5 / 1.0 / 1.5） | 4090 KV（O=1.0） |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 2.88 GiB | 127k / 108k / 90k | 618k |
| Qwen2.5-3B-Instruct（README 預設） | 5.75 GiB | 15k / 0.5k / 放不下 | 397k |
| Qwen2.5-3B-Instruct-AWQ | 2.50 GiB | 110k / 95k / 81k | 492k |
| Qwen2.5-7B-Instruct-AWQ | 5.19 GiB | 20k / 11k / 1.5k | 266k |

**含意**：
- 選哪個模型，幾乎決定了 5060 什麼時候變成 KV 受限（Q1）：3B BF16 一開始就受限，甚至可能啟動不了；1.5B 或 3B-AWQ 要到高並發、長 prompt 才受限。
- 建議 smoke test 先用 Qwen2.5-1.5B-Instruct，再試 3B BF16 是否能啟動。
- 拿實際的 `num_gpu_blocks` 回推 O，修正這張表。

## 2026-11-23 Phase 1：模型與推導

見 [model.md](model.md)：
- 定式：固定硬體下的分配 LP。
- 引理 1：穩定上界 $\Lambda_{\text{thr}}$。
- 引理 2：靜態分流可以達到 $\Lambda_{\text{static}}$，但它**不是**動態路由器的上界。這修正了計畫書的「理想上界」。
- 引理 3：round-robin 的閉式解。
- 定理 1：兩種卡時是門檻結構。
- 推論 1：依長度分流的條件。
- 預測 P1–P4，附通過條件與對照組。

**待團隊決定，量 μ 之前必須定好**：$T_{\text{TTFT}}$、$T_{\text{TPOT}}$、$\alpha$。

## 2026-11-23 Phase 2：驗證

- 數值驗證（`analysis/test_upper_bound.py`，seed 0）：
  - 定理 1：2000 個兩卡型隨機例子，LP 和門檻解的最大相對差 5.2e-14。
  - LP 最佳性：500 個 1–4 卡型例子，每例 50 組隨機分流比例都不超過 LP。
  - 引理 3：公式與直接計算一致。
- 變異測試：把 `solve_two_types` 的排序反轉後，測試在第 0 個例子就失敗（35.15 vs 26.88），所以測試不是空的。
- 獨立審查（2026-11-23，另一個 agent，只給檔案、不給結論）：**4 個 WRONG、12 個 GAP、8 個 NIT**。定理 1 本身正確。關鍵反例都已自己重跑確認：
  - round-robin 能撐 1.528，是 $\Lambda_{\text{static}}$ 的 1.30 倍；
  - M/D/1 下長類別的 SLO 達成率只有 0.657；
  - 有 0 容量時，閉式解算出 10.0、LP 是 4.444。

| 項目 | 問題 | 處理（model.md v2） |
|---|---|---|
| W1 | 「SLO 可承受速率 ≤ Λ_thr」在 α<1 時錯：路由器可以丟掉難的類別 | 限定「每筆請求最終都會完成」；以類別計算達成率時上界是 Λ_thr/α；以全部請求計算時沒有上界（附反例）。專題的定義改成以類別計算、不丟請求 |
| W2 | 引理 3 對 μ 說「恰好」錯：確定性 round-robin 會讓到達更規律，SLO 容量反而更高 | 引理 3 只講穩定；Λ_static 改稱參考速率 |
| W3 | 推論 1 的「單一輸入門檻 τ」錯：有多個輸出區間時，每個輸出區間各有一個門檻 | 改成只看輸入長度時，先合併類別（`merge_classes`），再套定理 1 |
| W4 | P2 的 ρ≥0.8 不等於單調；「只有在 P2 成立時」的方向也不對 | P2 改成直接檢查單調（容許 5% 雜訊）與效果大小；用合併後的比例；「若」而非「只有在」 |
| G1 | A1 只寫了 ≤，卻在別處當等式用 | 拆成 A1a（上界）、A1b（可以達到），各處標明用哪一個 |
| G2 | A1-SLO 連 M/D/1 都不成立 | 標為啟發式；新增檢查 C1，沒通過就不用 Λ_static |
| G3/G4 | Λ_static 的定位、引理 2 的隱藏條件 | 均勻隨機（不能用 round-robin）、類別獨立同分佈、Λ_static>0 |
| G5 | 路由時不知道輸出長度 | 假設 A3 加註；新增 `merge_classes` 與測試 5 |
| G6 | 閉式解遇到 0 容量會默默算錯 | 定理 1 允許 r∈[0,∞]；`solve_two_types` 遇到 0 容量直接拒絕 |
| G7 | 測試抓不到部分錯誤 | 加了雙向檢查、多卡型的引理 3、Λ_pool、合併類別的測試；6 個變異全部被抓到（只改係數的那個與原式等價，改成連 bounds 一起改） |
| G8 | P3 的混合方式與類別組合不對 | 每筆請求獨立抽類別；用實際完成的類別比例；改成 prefill 重 + decode 重 |
| G9 | P4 的量法未定義；超載時 round-robin 的完成率會趨近 Λ_pool | 定義「最大穩定到達率」（積壓量斜率）；對照組改成 Λ_pool；區分門檻 1.353 |
| G10 | P1 的觀測飽和會漏掉「准入時排隊、沒有 preemption」的情況 | 改成 preemptions>0 ∨ running_max<c |
| G11 | 並發格點沒到飽和時 ν̂ 偏低 | 加上飽和檢查（最後一格仍高 5% 以上就要加格點）；README 改成 c 到 128、rounds 8 |
| G12 | 引理 1 需要各類別的長期到達率存在 | 新增假設 A5 |
| NIT | Little's law 不精確、P2 對照組、P3 區分門檻 3.09、複雜度 O(C²)、邊界情況 NaN、「不分卡型的代價」說法、μ̂≤ν̂、過時的文字 | 全部照改；新增 Λ_pool（引理 1b）取代「不分卡型的代價」的錯誤說法 |

**審查帶來的新結果**：不看類別的動態路由器（P2C、JSQ）的上界是 $\Lambda_{\text{pool}}=\sum_g N_g/L_g$（引理 1b），比 $\Lambda_{\text{RR}}$ 高。這改變了 HAMi 切片的結論：切片只對平均分配的路由器有容量上的好處（引理 4、5）。

**Phase 2 關卡：通過**。沒有未處理的 WRONG；所有修改後的敘述都有證明，或標明是假設或參考值。

## 2026-11-23 KubeRay 與 HAMi 切片：查證紀錄

使用者指示：主體是 KubeRay，加上 HAMi GPU 切片的比較。以下都是讀原始碼或官方檔案確認的：

- **HAMi v2.9.0**（git tag，`3a006c6`）：
  - 資源：`nvidia.com/gpu`（實體卡數）、`nvidia.com/gpumem`（MB）、`nvidia.com/gpumem-percentage`、`nvidia.com/gpucores`。
  - 只要求整張顯存而沒設 `gpucores` 時，准入階段會自動補 `gpucores: 100`（`docs/config.md`）。
  - `nvidia.com/use-gputype` 是不分大小寫的子字串比對（`pkg/device/nvidia/device.go:465-469`），所以 "RTX 4090" 就能對上。
- **HAMi-core**（master `4314e0a`，2026-11-21）：
  - 算力限制是「self-implemented time-sharing」。
  - `GPU_CORE_UTILIZATION_POLICY` 未設定時，共享區的 `utilization_switch` 初始化為 1，所以 1–99 的限制會生效。
  - 叢集上 HAMi 2.9 附帶的版本可能不同，冒煙測試時要確認。
- **KubeRay v1.7.3**（2026-11-23 發布）：
  - RayCluster CRD 的 workerGroupSpecs 有 `resources`（Ray 邏輯資源，會覆蓋 rayStartParams）與 `labels`。
  - CRD 的 sha256 寫死在 `scripts/validate_manifests.py`。
- **Ray 2.60.0**（最新）：`ray[llm]` 綁定 `vllm[audio]==0.29.0`（`python/setup.py:390`）。
  - Docker Hub 上沒有 `rayproject/ray-llm:2.60.0-*`，只有 `rayproject/ray:2.60.0-py31x-cu12x`。
  - 所以映像改以 `vllm/vllm-openai:v0.29.0-x86_64-cu129` 為底，再裝 `ray[serve,llm]==2.60.0`，並在建置時斷言版本。
- **vLLM v0.29.0**：
  - 有 `x86_64-cu129` 映像（2026-09-09），`torch_cuda_arch_list` 含 8.9 與 12.0。
  - 支援 `return_token_ids`、`/version`、`vllm:cache_config_info` 等 `sweep.py` 用到的功能。
  - **profiling 預設映像因此從 v0.32.0 改成 v0.29.0**，讓 profiling 與服務的 vLLM 版本一致。
- **manifest 驗證**：
  - `scripts/validate_manifests.py` 用 KubeRay CRD schema（strict，不允許多餘欄位）檢查 RayCluster 與 5 個產生的 pod YAML，全部通過。
  - 變異測試：欄位名稱打錯（`maxReplica`、`nodeSelecter`）、型別錯（`num-gpus: 0`）都會失敗。
  - 檢查不到的：HAMi 資源的數值、映像是否存在、准入 webhook 的改寫。
- **跟原計畫書的衝突**：計畫書寫「不安裝 KubeRay operator」。主體改成 KubeRay 後，operator 與 CRD 要由叢集管理者安裝。

**SLO 門檻（T_TTFT、T_TPOT、α）仍待團隊決定**，要在量 μ 之前定好。

## 2026-11-23 Phase 5（部分）：分析程式在資料出現前寫定

使用者指示：先做「分析程式」與「給隊友在叢集上跑的腳本」。目前**沒有任何量測資料**。

**分析程式**（`analysis/estimate.py`、自我檢查 `analysis/test_estimate.py`）：
- 實作 `docs/model.md` 第 4 節的估計方法（ν̂、μ̂、最大穩定速率、飽和完成率），與 P1–P8、C1 的通過條件。
- 第 4、5 節沒寫明的細節定為 D1–D16，寫在 `estimate.py` 開頭，之後不改。
- `loadgen.py` 的 `_meta.json` 加上 `t0_epoch`（排定時間的 0 點）；`kv_capacity.py` 抽出 `kv_bytes_per_token`。
- 自我檢查：答案已知的合成資料（FIFO 佇列的積壓斜率、P1 的邊界、P5 照第 7.3 節逐項算等），
  加上對假 vLLM server 實際跑 `sweep.py`、`loadgen.py`。27 個變異（故意改錯的版本）全部被抓到。

**獨立審查**（另一個 agent，只給檔案、不給結論）：2 個 WRONG、8 個 GAP、1 個小問題，其餘 OK。審查者另外對假 server 注入 25% 的 HTTP 500，確認失敗的請求不會讓程式出錯、時間基準一致。

| 項目 | 問題 | 處理 |
|---|---|---|
| WRONG 1 | 掃描一直沒遇到不合格時，「最大穩定速率」與 μ̂ 會回傳最高的速率，其實只是下界。會讓 P8b、P4b 上側比較容易通過 | D2：只是下界時拒絕，要再往上加速率 |
| WRONG 2 | 最大並發數缺值（NaN）或只有一個並發數時，ν̂ 仍標成「已飽和」；使用 ν̂ 的地方也沒有檢查 | D1：要有證據才標已飽和；新增 `saturated_nu`，未飽和就拒絕（`p2` 已使用） |
| 小問題 | P4 在剛好 −15% 時因浮點誤差判定不通過，跟 P4b、P8a 不一致 | 改成區間比較 |
| GAP 4 | P8 的 G 需要切片在每個類別的容量，但 P6 只量兩類；而且 5060、4090 用 sweep 的 ν̂，切片用 open-loop，兩種量法的偏差會直接影響 G | D13：G 的三種卡都用飽和完成率；D14：叢集實驗的負載定為 P3 的兩類各半 |
| GAP 5 | P3 的 ν_lin 用 sweep 的 ν̂，跟混合負載的量法不同（第 4 節其實寫飽和完成率「給 P3、P6 用」） | D13：ν_lin 也用單一類別的飽和完成率 |
| GAP 6、7 | 快速失敗的請求會讓積壓斜率變大，看起來不穩定，對 P8b、P4b 上側有利；client 跟不上（lag 大）時實際送出的負載變少，會高估穩定速率。這兩種情況都沒有被擋下 | D12：有效條件 = lag p99 ≤ 0.1 秒、除了逾時以外沒有失敗；μ̂、最大穩定速率、飽和完成率遇到無效的結果會拒絕 |
| GAP 8 | P8a 的「無法區分」漏了 G ≤ 1/1.353 的一側（切片比 5060 慢很多時 G 可能小於 1） | D15；`docs/model.md` 第 7.3 節同步更正 |
| GAP 9 | D6 原本用 log 尺度的最近格點，偏離第 5 節的字面「最接近」。在 Azure conv trace 上有 9.4% 的輸出會對應到不同格點 | 改回字面（線性距離）。**揭露**：改之前審查者在簡化的 roofline 模型上算過兩種的 spread（log 1.258、線性 1.285，門檻 1.2，兩者都通過）。改的理由是照字面，不是這個數字 |
| GAP 10 | P5：切片數沒有檢查、忽略 JSON 裡的 `gpu_memory_utilization` 與 `cache_dtype`；33% × 3 = 99%，實際顯存比 M 少約 1% | 檢查切片數與 16-bit KV、util 取自 JSON；另外報告用各切片實際顯存算的預測（描述性，不用來判定）；`smoke_check.sh` 多抓 vLLM 的 `total_gpu_memory`，用來確認 vLLM 看到的總顯存 |
| GAP 11 | P7 沒有篩 (128, 512)、c=1；C1 對沒出現的類別會直接通過；`nu` 沒檢查 `--rounds 8` | 都照改（D11、D16；`nu` 會提醒） |

審查的反例腳本在修正後重跑：原本的錯誤都變成拒絕或正確的值。

**叢集腳本**（`scripts/smoke_all.sh`、`scripts/check_no_cluster_info.sh`，`scripts/smoke_check.sh` 擴充）：
- 一個指令跑完冒煙測試的三件事：A. vLLM 0.29 在 5060 / 4090 上能跑；B. 4090 切 3 份時每份看到的顯存；C. NetworkPolicy 有沒有生效。
- C 的判定有兩個對照：同 namespace 要連得到 vLLM；`PROBE_NS` 要連得到 API server。對照不成立時結果是「無法判斷」。
- 結果記錄指令、時間、git commit、GPU 型號、driver、顯存；IP 與節點名稱在 log 裡換成 `<ip>`、`<node>`，不記錄 GPU UUID。`results/smoke/` 改成進版控。
- 驗證：用假的 kubectl 與假 vLLM server 跑完整流程。NetworkPolicy 的通過、沒生效、無法判斷都試過。過程中修了兩個問題：macOS 的 sed 遇到中文會中斷整支腳本；bash 3.2 把變數後面的全形字當成變數名稱的一部分。**尚未在叢集上執行。**

**Phase 5 關卡：未通過**。分析方法已寫定；還缺 SLO 門檻（T_TTFT、T_TPOT、α，團隊決定），以及由冒煙測試實測時間推出的執行計畫與時間估計。

## 2026-11-24 SLO 門檻提案

- `docs/slo_proposal.md`：建議 T_TPOT = 100 ms、T_TTFT(L) = max(1 s, L / 1536 token/s)、α = 0.9（每個類別分開算），互動等級（0.5 s / 30 ms）與 α = 0.99 只當描述性結果。依據是 MLPerf Llama3.1-8B 的門檻（已對 `loadgen/mlperf.conf` 抽查）、10 篇論文與人的閱讀速度。
- 還沒有任何量測資料，所以不是依資料挑的。**待團隊決定**；決定前不量 μ。

## 2026-11-24 新方向：Phase 0 修正（草稿）與路由器的 Phase 1–2

使用者指示：把專案做成能展現分散式系統能力，先做方向 1（異質感知路由器）與方向 2（過時狀態下的多路由器）。方向的調查與前作比較見 `research/directions.md`。

**Phase 0 貢獻聲明修正（草稿，待團隊同意）**：
- **新方法**：SB 路由器，依 LP 從量到的容量算出分流比例，同型內用 P2C；實作成 Ray Serve 自訂路由器（`serving/hetero_router.py`）。
- **新理解**：
  - Ray 預設 P2C 在異質卡上的上界（引理 R4，可以事先算出）；
  - Ray 實際的快取機制下，多路由器的過時資訊在 KV 受限的異質 replica 上的代價與改法。
- **特性分析**：P1、P2、P5–P7 不變。
- **降級**：定理 1 降為工具，不當主要新意（Demystifying，arXiv 2502.00722，已涵蓋）。
- **改名**：arXiv 2603.12707 已用 HeteroServe 這個名字。

**Phase 1**：`docs/router.md`。內容是 Ray 2.60 的路由機制（讀原始碼）、模型、引理 R0 / R2 / R4、定理 R1、猜想 R1'、命題 R3、預測 R-P1–R-P4。

**Phase 2**：
- 模擬器 `analysis/routesim.py`，檢查在 `analysis/test_routesim.py`（約 10 秒）：
  - processor sharing 符合 M/D/1-PS；
  - toy 例子裡 RR、WRR、SB+JSW、SB+P2C、P2C 的穩定門檻都跟理論一致；
  - 一個路由器時快取的有效值永遠準確。
- 獨立審查（另一個 agent，只給檔案、不給結論）：**4 個 WRONG**，其餘多為 GAP。

| 項目 | 問題 | 處理 |
|---|---|---|
| W1 | Ray 的 P2C 只要有一個候選在快取裡，就只在有快取的裡面選，沒快取的在背景探測。模擬器原本當場探測再比較，R-P3 會低估約 10%；「一個路由器 = 每次探測」也只在簡化規則下成立 | 模擬器改成 Ray 的規則（已對 `request_router.py:1083-1114` 確認）；測試改成檢查「一個路由器時有效值永遠準確」 |
| W2 | 「從有 replica 的節點進來就一定給本機」對 Ray Serve LLM 的預設 app 不成立：proxy 先給 ingress，ingress 的 handle 預設不做就近路由（已確認 `handle_options.py:21`、direct streaming 預設關） | `docs/router.md` 第 1 節改寫；路由器數 = ingress 的 replica 數，`research/directions.md` 同步改 |
| W3 | 模擬中 P2C 撐不到 Λ_pool 的原因寫錯：不是看請求數，而是只從 15 個裡挑 2 個。審查給出上界 min_B pool(B)/P(兩個候選都在 B)，toy 例子 = 30.55 = 0.768 Λ_pool | 新增引理 R4（證明：兩個候選都在 B 的請求是 Poisson 分流，對 B 套引理 1b）與 `upper_bound.p2c_bound`；模擬確認 P2C 在上界的 0.9 倍穩定、1.1 倍不穩定（上界是緊的） |
| W3 的後果 | `docs/model.md` 的 P4b 原本是 [0.85, 1.05] × Λ_pool。4090 比 5060 快超過 3.49 倍時它不可能通過，可以事先算出 | **資料出現前更正**：P4b 改成以 Λ_P2C 為準；`estimate.p4b` 與測試同步更新 |
| W4 | 浮點殘值讓空的 replica 的剩餘工作量不是 0，JSW 的平手處理失效，只影響各 replica 的負載分佈統計 | replica 清空時歸零 |
| GAP | 定理 R1 的證明梗概：PS 全速時可以嚴格等價於中央 M/G/N FCFS；一般的 A6 要工作量有上限；JSW 需要準確的剩餘工作量，路由器看不到 | 改寫證明；JSW 標明是 oracle 對照，實作版是 R1'（猜想） |
| GAP | R-P2 的下界太鬆（0.633 Λ_thr < Λ_pool，WRR 也會通過） | 改用可以事先算出的準確值 λ_max(x̂) |
| GAP | R-P3 的效果對單一請求速率上限 κ 很敏感（toy：κ=1 時 2.1 倍，κ=1/8 時 1.3 倍） | 模擬器加入 κ；R-P3、R-P4 的數字要用實測校正 κ 後再寫定，區間包含 1 就判定無法區分 |
| GAP | 依工作量的 P2C 在快取下會被冤枉；到達與路由共用亂數；P99 丟掉未完成的請求；R0 的 0·∞ 慣例 | 只在 T=0 或推送時比較依工作量的 P2C；拆成兩個亂數流（可以成對比較）；P99 把未完成的請求以下界計入；R0 補上慣例 |

**原型**（Phase 4 之前的工程準備，不是實驗）：
- `serving/hetero_router.py` 搭配假 replica（`serving/mock_llm.py`），在本機 Ray Serve 2.60 上做端對端檢查（`serving/test_hetero_router.py`）：分流完全照 x。
- 實作時發現兩件事：
  - 不能用 `FIFOMixin`，它會把選好的 replica 交給別的請求；
  - 假 deployment 的 `max_ongoing_requests` 要跟 Ray Serve LLM 一樣設成 10^9，否則 replica 滿了會拒絕，請求會被轉到其他卡型。

**Phase 2 關卡（路由器）：通過**。沒有未處理的 WRONG；R1' 標為猜想，R-P3、R-P4 的數字等 κ 校正後才寫定。

## 2026-11-24：方向 2 的 Phase 3 檢查（事先登記）與分流設定工具

使用者指示：在叢集資料進來前，(1) 用假 replica 量多個路由器時過時資訊的實際影響，(2) 寫工具把 sweep 結果轉成路由器的分流設定。

- (1) 定成 Phase 3 的檢查：routesim 對 Ray 快取的模型 vs 真實的 Ray Serve 2.60。設計與通過條件 V1、V2 在 `docs/router.md` 第 9 節，**在算模擬區間與執行之前寫定**。
- MockLLM 改成跟 routesim 共用 `Replica`（processor sharing），完成時間用計時器排定，取代原本每 2 毫秒檢查一次；`test_hetero_router.py` 加上不用 Ray 的 PS 檢查。
- (2) `analysis/estimate.py fractions`：sweep 的 ν̂ → 合併同一個輸入格點的輸出（推論 1）→ LP → `HeteroRouter` 的 `request_router_kwargs`；同時印出 Λ_thr、Λ_pool、Λ_P2C、Λ_RR、知道輸出長度時的 Λ_thr（命題 R3），以及 R-P1 跟 WRR、P2C 能不能區分。toy 例子：跟 P2C 可以區分，跟 WRR **不能**（48 / 39.8 = 1.21 < 1.235）。

**(1) 結果**（細節在 `docs/router.md` 第 9 節）：
- 第一次執行**無效**：快取期限用 deployment 的 `runtime_env` 設，路由器實際上沒吃到（仍是 10 秒）。是在 R8_T0 的 V1 不通過、往下查時發現的。改成在 `ray.init` 前設環境變數，並把「實際的快取期限 = 設定值」加進有效條件；通過條件與模擬區間沒改，三個設定全部重跑。
- 重跑：V1 三個設定都通過（4.62、4.68、8.57，模型秒），V2 比值 1.83 ∈ [1.62, 2.36] 通過。
- **Phase 3 關卡（routesim 的快取模型）：通過**。R-P3、R-P4 仍等 κ 校正後才寫定數字。
- 流程上的教訓：設定值要在執行中直接讀回來驗證，不能只看環境變數有沒有設。之後的叢集實驗（R-P3）照做。


## 2026-11-24 冒煙測試全部通過；P5 依預登記判定未通過

結果：`results/smoke/20261124T085017Z/`（`p5.txt` 是 `estimate.py p5` 的原始輸出）。

**冒煙測試**（vLLM 0.29.0、Qwen2.5-1.5B-Instruct、`gpu_memory_utilization=0.85`）：
5060、4090 整張、4090 切 3 份（free）各 11 項檢查全過。NetworkPolicy 沒有生效：`test` namespace 連得到 vLLM（flannel 不執行 NetworkPolicy）。
前兩次的 FAIL 是檢查腳本的問題與 4090 的 Error 804，處理方式見 `research/env_check.md` 與 git log。

| pod | 容器內 memory.total | vLLM 看到的總量 | 權重+非 torch / 激活 / CUDA graph | KV cache | KV token |
|---|---|---|---|---|---|
| 4090 整張 | 24564 MiB | 23.63 GiB | 3.62 / 0.57 / 0.07 GiB | 15.9 GiB | 595,520 |
| 4090 切片 ×3（每片） | 8106 MiB | 7.92 GiB | 3.62 / 0.57 / 0.07 GiB | 2.54 GiB | 95,152 |
| 5060 | 8151 MiB | 7.52 GiB | 3.62 / 0.55 / 0.10 GiB | 2.22 GiB | 82,944 |

**P5（預登記）**：預測 259,381，實測 285,456（3 片合計），誤差 +10.05%，門檻 ±10% → **未通過**。有區分力（依比例切分 = 595,520）。

**事後診斷（不改變判定）**：
- 每個 pod 的固定開銷完全相同（4.26 GiB），所以「開銷與切片大小無關」這個假設成立。
- 差在 M 的取值：公式用 nvidia-smi 的 memory.total（24564 MiB = 23.99 GiB），但整張卡上 vLLM（CUDA）看到的只有 23.63 GiB，
  差 0.36 GiB 是 driver 保留。HAMi 切片則是把 memory.total 的 33% 直接當上限（8106 MiB = 7.92 GiB），**不扣 driver 保留**。
- 改用 CUDA 可用量 M = 23.63 GiB，預測 282,190，誤差 +1.2%。這是看過資料後才換的輸入，只能當解釋，不能當通過。
- 衍生的風險：3 片的 HAMi 上限合計 24318 MiB（23.75 GiB）> 整張卡 CUDA 可用 23.63 GiB。在 0.85 下沒事（實際用 3 × 6.73 GiB），
  但 `gpu_memory_utilization` 接近 1 時，3 片同時用滿可能超出實體顯存。

**對後續的影響**：P6、P7 與引理 5 若用到切片容量，用實測的 `num_gpu_blocks`，不要用公式推算。
要不要把「M = CUDA 可用量」寫成新的預測、在別的模型或 K 值上重新驗證，等團隊決定。


## 2026-11-24 RTX 5060 closed-loop 掃描；P1（5060）通過

結果：`results/profiling/20261124t130112z-sweep-rtx5060/`（`nu.txt`、`p1.txt` 是 `estimate.py` 的原始輸出）。
設定：vLLM 0.29.0、Qwen2.5-1.5B-Instruct、`gpu_memory_utilization=0.85`、`num_gpu_blocks=5184`（82,944 token）；
in ∈ {128, 512, 1024, 2048, 3072} × out ∈ {64, 256, 1024} × c ∈ {1, 4, 16, 64, 128}，每點 8 輪，共 75 點、約 2 小時 57 分。
負載 pod 與 vLLM 在同一個節點（叢集內，不經過 port-forward）。

- 請求：25,920 個中有 25,919 個成功；1 個 `ServerDisconnectedError`（in=512、out=256、c=1）。依 D3 算失敗，不重跑。
- **P1（預登記）：通過**。準確率 75/75 = 100%，沒有判錯的點；對照組 [c ≥ c0] 最好是 86.7%（< 90%），所以有區分力。
- **ν̂**：15 組 (in, out) 中，12 組已飽和；in=128 的 3 組到 c=128 還沒飽和（標成未飽和，依 D1 不能用）。
  要補的話，in=128 的並發數要加到 256（= `max_num_seqs`）。
- 描述性觀察（不是預測，不用來判定）：
  - c=1 時 TPOT 約 9.3–9.6 ms，跟輸入長度幾乎無關；TTFT 從 21 ms（in=128）到 274 ms（in=3072），大致跟輸入長度成正比。
  - 短輸出、高並發時 TPOT 被 prefill 拉高很多（in=1024、out=64、c=128：129 ms），長輸出反而較低（out=1024：26 ms）。
  - KV 用滿後 TTFT 暴增：in=3072、out=1024、c=128 的 TTFT p50 = 120 s。


## 2026-11-25 RTX 4090（整張）closed-loop 掃描；P1（4090）依預登記判定未通過

結果：`results/profiling/20261124t175624z-sweep-rtx4090/`（`nu.txt`、`p1.txt` 是原始輸出）。設定與 5060 相同；
`num_gpu_blocks=37220`（595,520 token）。75 點、約 59 分鐘。負載 pod 與 vLLM 同節點。

- 請求：25,920 個中 25,918 個成功；2 個 `ServerDisconnectedError`，都在 c=1（in=1024/out=64、in=3072/out=64）。
- **P1（預登記）：未通過**。準確率 66/75 = 88%（門檻 90%），9 個判錯的點不都在邊界旁；對照組也是 88%。
  - 在這組掃描範圍內，公式預測**沒有任何一點**會用滿 KV（最大 128 × 256 = 32,768 block < 37,220），實測 KV 最高 0.86、沒有 preemption。
    所以 9 個判錯全部是「預測不飽和、觀測飽和」，而觀測飽和全部來自 `running_max < c`。
- **事後診斷（不改變判定）**：9 個點分兩類。
  1. 量測假象（4 點：in=128/out=64 c=16、c=64；in=512/out=64 c=64；in=2048/out=64 c=4）：點很短（4–11 秒），
     metrics 每 1 秒取一次，`running_max` 取樣不到真正的峰值。其中 in=128/out=64 c=16 另有 12 個請求的 TTFT 卡了約 10.3 秒（其他請求 16 ms），
     原因未查明；這一點的 ν̂ 不可信（12.1 req/s，c=4 時是 11.9、c=64 時是 133）。
  2. 算力（prefill）飽和而不是 KV 飽和（5 點：out=64、in ≥ 1024、高並發）：KV 只用了約 22%，但 waiting 很多。
     例如 in=3072/out=64，c=64 與 c=128 的 running 都停在 43：完成率 11.7 req/s × 每個請求 decode 約 3.6 秒 ≈ 42（Little's law），
     也就是 prefill 速度決定了同時在 decode 的數量，其餘請求排在 waiting。
  - P1 的觀測定義用 `running_max < c` 涵蓋「KV 不夠而在准入時排隊」（審查 G10），但在 4090 上這一項主要被 prefill 排隊觸發，量的是另一件事。
    5060 上沒有出現這個問題，因為 KV 比算力先用完（例如 in=2048/out=64，running 39 × 132 block ≈ 5,148 ≈ 5,184）。
- **ν̂**：15 組中 8 組已飽和；7 組（in ≤ 512 全部，與 in=1024/out=1024）到 c=128 還沒飽和，不能用。
- **負載產生器的問題（兩次掃描都有）**：c=1 偶發 `ServerDisconnectedError`（共 3 次），以及少數請求卡住數秒到 10 秒。
  猜測是 aiohttp 重用了 server 已關閉的閒置 keep-alive 連線，尚未驗證。之後的實驗前要先查清楚。
- 對後續的影響：要在 4090 上檢驗 KV 轉折點，並發數要超過 `max_num_seqs`=256 才可能用滿 KV（in+out=4096 時要 c > 145），
  需要另外設計（加大 `max_num_seqs` 或改用更長的請求）；「觀測飽和」要不要分成 KV 與算力兩種，等團隊決定，不能回頭改 P1。


## 2026-11-25 sweep 對路由器部分的影響

依 `docs/router.md` 第 10 節。沒有新的量測，只用 Ivan 的兩次 sweep。

- **第 5 節的前置還不能做**：4090 有 7 類、5060 有 3 類的 ν̂ 未飽和（D1），Azure conv trace 有 41% / 14% 的請求落在這些類別。
  P2、R-P1 的分流比例、R-P3 / R-P4 的數值都卡在這裡。補量的指令寫在第 10 節（並發數 128、256、512）。
- **D17（補量前寫定）**：同一種卡有多份掃描時，後面的檔案有的類別整個取代前面的；`estimate.py` 的 p2、fractions 接受逗號分隔的檔案。`test_estimate.py` 有測。
- **引理 R5（新，已證明）**：兩種卡的速度比都在 $[r_{\text{lo}},r_{\text{hi}}]$ 時，$\Lambda_{\text{thr}}/\Lambda_{\text{pool}}\le r_{\text{hi}}/r_{\text{lo}}$。
  `test_upper_bound.py` 第 7 項，2000 個隨機例子沒有違反，上界是緊的。
- **描述性**：兩邊都飽和的 8 類，速度比 3.375–3.941（比值 1.168 < 1.235）。補量後若仍在這個範圍，R-P1 對 WRR 在跑之前就判定無法區分。
  P2 不判定（in ≤ 512 沒資料）。
- κ 粗估（描述性）：5060 約 0.10、4090 約 0.08，接近 toy 例子的 κ = 1/8，R-P3 的效果可能比 1.83 小。
- 叢集網路：跨節點 pod IP 不通、兩台節點的 clusterDNS 設錯，會擋住 KubeRay 本身與所有跨卡型的路由實驗。
  KubeRay v1.7.3 的 worker 用 head 的 FQDN 連 GCS（讀 `pod.go` 確認）。要請管理者處理。



## 2026-11-25 vincentCH 的 11/24 筆記：Phase 0 重開

HackMD 更新（`research/survey_vincentCH.md` 重新擷取）。**HackMD 是專題的正確定義**：SLO 是硬限制，LP 的係數像 Cauchy 一樣實測「SLO 下能撐多少」。
repo 理解錯：`docs/model.md` 的主線是不看 SLO 的飽和吞吐量 ν，SLO 版本（μ）只當參考。之後 repo 跟 HackMD 衝突時，以 HackMD 為準、改 repo。

- 依研究流程，這屬於 Phase 0（問題與貢獻）被推翻，回到 Phase 0，不在原本的主線上修補。
- 回應與建議：`research/notes_1124_response.md`。主目標建議改成「SLO 下的最大請求速率」（LP 係數 μ̂），等團隊決定目標與 SLO 門檻。
- 已有的東西還能用：LP 程式（換成 μ）、`mu_hat`、P5（回答 HAMi 切片的問題）、Ray 預設路由器在 12 + 3 上的損失、過時狀態的實驗（排隊數這個因素）。
- 在團隊決定前，不再加新的 ν 相關推導或預測。


## 2026-11-25 依 HackMD 改寫 model.md（v3）；Phase 1 重寫、Phase 2 審查

- 舊版改名保存為 `docs/model_v2_nu.md`（原文不動，只加註「已取代」）。所有指向舊章節的引用改指向它。
- 新版 `docs/model.md` v3 照 HackMD 的問題順序寫：
  - 主目標：SLO 下的最大請求速率（建議），或用實測功耗當成本；
  - LP 的係數改成 SLO 容量 μ，依輸入長度區間量（每種卡 5 組）；
  - 兩層路由器；
  - 事先寫定 Q1（A-L 檢查）、Q2（LP 預測的 goodput），Q3、Q4 是描述性的。
- **獨立審查**（另一個 agent，對照 HackMD 與原始資料）：3 個 WRONG、6 個 GAP、4 個 NIT。全部修正後才 commit：
  - WRONG：
    - 附錄 A 原本說 v2 的推導換成 μ 全部成立。改成只有 LP 的代數性質成立；「是誰的上界」不成立；合併後的 μ 只能說 ≥ 調和平均。
    - 切片原本寫「唯一好處」是幫平均分配。其實也會提高 Ray 預設 P2C 的上界（驗算：19.1 → 20.1–23.8）。
    - 開頭原本說「沒標描述性的都判定過」。改成第 0–5、7 節的數字都是描述性的。
  - GAP：
    - Q2 同卡型內原本用 P2C，會系統性地高於 Λ*（v2 W2），改成均勻隨機。
    - Q1 改成「負載各半」，總負載 1.0 與 1.2，說明為什麼不是構造上必然。
    - μ 的量法改成從低往上（D2），列出要先補量 ν̂，並重估時間。
    - 命題 R3 需要每個 (in, out) 的容量。
    - 功耗還沒有資料，閒置功耗要算進去。
    - 補上 HackMD 的範圍改變（只把輸入長度放進 LP）、其他參考論文，以及「資料不支持兩代卡有結構性落差」。
  - NIT：
    - LP 改用 y 寫（λx 是雙線性）；
    - κ 對 1.8 倍的影響；
    - P1 的判錯點有兩類；
    - Ray 延遲佔比的前提。
- **Phase 2 關卡：沒有未修的 WRONG**。Q1、Q2 在任何 μ 資料前寫定。μ 還要等 SLO 門檻與 ν̂ 補量。

## 2026-11-25 負載產生器的兩個連線問題：已找到原因並修正

兩次掃描都有零星的請求卡住（全部在 ramp）與 `ServerDisconnectedError`（共 3 次，都在 c=1）。修正在 commit 5bdc954（`profiling/sweep.py` 的 `make_connector()`，`loadgen.py` 共用）。

1. **新連線卡在 DNS**
   - 證據：4090 in=128/out=64 c=16 卡住的 12 個請求，剛好是比前一點（c=4）多開的第 4–15 條連線，都卡約 10.3 秒（= 2 × 5 秒的 resolver 逾時）。
     aiohttp 對同一個名稱的同時查詢只發一次，所以 12 個請求一起等同一次查詢。
   - 在 node-29、node-10 各放一個 pod，每波 16 個同時查詢、共 960 次：p50 0.27–0.95 秒，超過 5 秒的有 1–31 次（node-10 最糟，最長 15.3 秒）。
   - aiohttp 預設 DNS 快取 10 秒，每個掃描點都比 10 秒長，所以並發數變大、要開新連線時都會重新查 DNS。
     本機計數：並發 4 → 16 → 64、中間閒置 12 秒，舊設定查 3 次，新設定（`ttl_dns_cache=None`）查 1 次。
   - 注意：ramp 階段 TTFT 超過 5 秒不一定是這個問題。例如 5060 in=1024 c=64 的 5–6 秒，是 64 個 1024-token prefill 同時湧入的真實排隊，修正後仍然存在。
2. **重用了 server 正在關的 keep-alive 連線**
   - vLLM（uvicorn）閒置 5 秒就關連線；aiohttp 預設 15 秒內都會重用，而且連線池先進先出（先拿閒置最久的）。
     c=128 之後接 c=1 時，會一條條用掉 c=128 留下的舊連線，約 5 秒時剛好碰上 server 正在關的那條。
   - 3 次失敗的發生時間（請求序號 × 單筆耗時）都在約 4.6–4.9 秒，前一點都是 c=128。
   - 本機重現（時間縮小 10 倍：server 0.5 秒，150 次試驗）：舊設定 6,476 個請求失敗 41 個（connection reset），client 閒置上限設成 0.6 倍 server 後 0 個。
     修正後 client 閒置 3 秒就丟掉連線。
3. **叢集驗證**：`results/profiling/20261125t080636z-sweep-rtx5060-connfix/`（node-29，in=128 → 1024 → 128，out=64，c=1–128，
   包含兩次 c=128 → c=1 的轉換）：5,184 個請求全部成功；跟舊掃描相同的點，TTFT、TPOT 幾乎一樣。
   限制：原本最明顯的 DNS 卡頓發生在 node-10（DNS 較慢），這次只在 node-29 驗證。
   （這次 run.log 的 git 欄位是正式機上舊的 git 紀錄，實際程式碼是 5bdc954，用 rsync 同步。）

**對已有資料的影響**：受影響的請求都在 ramp 階段，steady 的 TTFT / TPOT 統計不受影響。但點的 wall time（ν̂）與 `running_max` 會受影響，
4090 in=128/out=64 c=16 的 ν̂ 不可信。是否重跑由團隊決定；之後的 4090 掃描都用修正後的版本。


## 2026-11-25 ν̂ 補量完成（全部飽和）、P2 依預登記判定未通過；GPU 功耗；Q4 Ray Serve 的延遲

程式碼：`analysis/gpu_power.py`（新）、`scripts/q4_ray_overhead.sh` 與 `k8s/q4/ray-serve-pod.yaml.tmpl`（新）；
負載 pod 改成等 `/v1/models`（Ray Serve 的 OpenAI app 不一定有 `/health`）。
所有掃描都用修正後的負載產生器（5bdc954），負載 pod 與被測 pod 同節點。
（正式機的 `run.log` 裡 git 欄位是伺服器上舊的 git 紀錄；程式碼用 rsync 同步，以本 commit 為準。）

### ν̂ 補量（`docs/router.md` 第 10 節的指令，原樣執行）

結果：`results/profiling/20261125t120618z-sweep-rtx4090/`、`results/profiling/20261125t120748z-sweep-rtx5060/`；
D17 合併後的 ν̂：`results/profiling/20261125t120618z-sweep-rtx4090/nu_merged_both_gpus.txt`。

- 86,016 個請求全部成功，包括 node-10（原本 DNS 最慢的節點）上的 64,512 個 → 連線修正在 node-10 也成立。
- c ≥ 256 時 `running_max` 都到 256（= `max_num_seqs`），只有 4090 in=512/out=64（238–239）與 in=1024/out=64（125，prefill 瓶頸）例外，負載 pod 跟得上。
- **兩種卡 15 類全部飽和**（D1）。4090 / 5060 的 ν̂ 比值 3.37–4.10。
- **P2（v2 的預登記）：未通過**（`p2.txt`）。依 trace 合併後各輸入區間的 r = 3.91、3.88、3.51、3.80、3.77：不單調，最長 / 最短 = 0.96（門檻 ≥ 1.2）。
  跟 `docs/model.md` v3 第 2 節「吞吐量資料不支持兩代卡在不同階段有結構性落差」一致。

### GPU 功耗（描述性；HackMD 目標 B 用）

`analysis/gpu_power.py` 從正式機的 Prometheus（`nvidia_smi_power_draw_watts`，每 2 秒）依每個 sweep 點的時間窗查功耗。
GPU 用 UUID 指定（exporter 用 NodePort 抓，`instance` 不代表 GPU 所在節點）；UUID 不寫進結果檔。
結果：兩次完整掃描目錄裡的 `power_<gpu>.csv`。

- 滿載時：5060 約 104–119 W，4090 約 370–447 W。閒置（已載入模型）：5060 23 W、4090 11 W。
- **每個請求的能耗兩種卡差不多**：c=128 時 4090 / 5060 的 J/請求 = 0.77–1.36（15 類）。4090 快約 3.5–4 倍，但功耗也高約 3.5–4 倍。
  長輸出（out=1024）4090 省 10–23%；短輸出、長輸入時互有高低。
- 限制：短的點只有 2–3 個樣本（2 秒一筆），不可靠；c=128 的 4090 短輸入點當時還沒飽和；5060 部分點有 preemption（重算浪費的能量也算在內）。
  這表示目標 B（最少瓦數）的答案主要取決於 SLO 與閒置功耗，而不是每個請求的能耗。

### Q4：Ray Serve 本身的延遲（描述性）

結果：`results/profiling/20261125t125538z-sweep-rtx5060-direct/`、`results/profiling/20261125t130849z-sweep-rtx5060-rayserve/`。
node-29（5060），同一個映像、vLLM 0.29.0、Ray 2.60.0（`ray[serve,llm]`，啟動時安裝，版本已確認），相同引擎參數；
c=1、out=64、每個輸入區間 200 筆（steady 198 筆），兩邊都 0 失敗。

| 輸入 | TTFT p50 直接 | 經過 Ray Serve | 差（95% bootstrap CI） | TPOT p50 差 | E2E p50 差 |
|---|---|---|---|---|---|
| 128 | 21.1 ms | 57.6 ms | +36.5 [+36.3, +36.7] | −0.52 ms | +3.8 ms |
| 512 | 50.4 ms | 57.7 ms | +7.3 [+7.1, +7.5] | −0.05 ms | +4.6 ms |
| 1024 | 91.1 ms | 108.6 ms | +17.6 [+17.3, +17.8] | −0.21 ms | +4.3 ms |
| 2048 | 176.0 ms | 209.1 ms | +33.1 [+32.9, +33.5] | −0.47 ms | +3.8 ms |
| 3072 | 272.4 ms | 310.1 ms | +37.7 [+37.4, +38.0] | −0.53 ms | +4.0 ms |

- 經過 Ray Serve 的 TTFT 落在約 50 ms 的格子上（57.6、57.7、108.6、209.1、310.1 ms），E2E 卻只多約 4 ms，TPOT 反而變小。
  解讀（未驗證）：Ray Serve LLM 把串流的 token 每約 50 ms 打包送出一次，第一個 token 要等到下一個打包時間點（最多晚約 50 ms）；
  固定的額外延遲約 4 ms。TPOT 變小是打包造成的量測假象（後面的 token 成批到達）。
- 對 SLO 的影響：互動等級的 TTFT 門檻是 0.5 s，最多晚 50 ms 就佔 10%；短輸入的 TTFT 從 21 ms 變 58 ms。
  之後量 μ 時，要決定是直接打 vLLM 還是經過 Ray Serve，兩者的 TTFT 分佈不同。
- 下一步（建議）：把 Ray Serve LLM 的串流打包間隔設成 0 或較小值再量一次，確認上面的解讀。

## 2026-12-03 第一次多卡分流比較：baseline 對 LP 分流（2 張 5060 + 1 張 4090）

結果：`results/fleet/20261203t063125z-fleet/`（`summary.csv`、每次的每筆請求 CSV）。程式：`profiling/fleet.py`（負載產生器兼路由器）、
`analysis/fleet_plan.py`（用 ν̂ 解 LP）、`analysis/fleet_report.py`、`scripts/fleet_compare.sh`。

**跟 docs/model.md 的差別（簡化版的 Q3，不是 Q2）**：
- LP 用飽和吞吐量 ν̂（`nu_merged_both_gpus.txt`）解，不是 SLO 容量 μ（μ 還沒量）。
- SLO 暫用 `docs/slo_proposal.md` 的提案 A（TTFT ≤ max(1 s, L/1536)、TPOT ≤ 100 ms、α = 0.9），**團隊還沒決定**。
- 路由器在負載產生器裡（送出前決定），沒有經過 Ray Serve；vLLM 與負載 pod 都用 hostNetwork、連節點實體 IP（見 research/env_check.md 2026-12-03）。
- 每個 (策略, 速率) 只跑一次、180 秒；同一速率下四個策略的請求序列相同（同一個種子），策略的先後依速率輪換。

設定：5060 × 2（node-30、node-31）、4090 × 1（node-10），負載 pod 在 node-11（只用 CPU）。Poisson，
類別 = Azure conv trace 的輸入長度與輸出組成（docs/model.md 5.1）。速率 12–42 req/s，間隔 6。

ν̂ 上的預測（`plan.json` 的 bounds）：Λ_RR = 21.8、Λ_pool = 41.1、Λ* = 41.7 req/s。
LP 的解：輸入 1024 的 70% 送 5060，其餘全部送 4090；weighted 依卡型速度隨機（4090 拿 65%）。

| 策略 | goodput（每個輸入長度達標 ≥ 0.9 的最大量測速率） | 36 req/s 時最差類別的達標率 | 36 req/s TTFT p99 | 36 req/s TPOT p99 |
|---|---|---|---|---|
| rr（baseline） | **18**（24 時 0.41） | 0.33 | 94.9 s | 99.7 ms |
| weighted | 36（42 時 0.09） | 0.991 | 0.89 s | 79.4 ms |
| lp | 36（42 時 0.16） | 0.971 | 1.15 s | 51.3 ms |
| p2c（即時準確的請求數） | 36（42 時 0.33） | 0.979 | 1.32 s | 84.4 ms |

- **round-robin 在 18 與 24 之間崩潰**，跟 Λ_RR = 21.8 的預測一致；其他三個在 36 與 42 之間，跟 Λ_pool ≈ Λ* ≈ 41 一致（SLO 下的容量比 ν 低一些）。
  所以「看卡型」值約 2 倍；「看請求長度」（LP 對 weighted）在這個格點上**看不出差別**，跟 ν 上只差 1.4% 的預測一致。
- LP 的 TPOT 尾端最好（36 時 p99 51 ms，weighted 79 ms）：5060 只收 1024 的請求，不會有長 prefill 插進來；
  但 TTFT 尾端較差（4090 收了所有長輸入）。這是描述性的觀察，只有一次。
- 兩張 5060 不一樣：36 req/s 時同樣的策略，兩張的達標率差到 0.92 對 1.00（LP）、0.97 對 1.00（weighted）。原因未查。
- 42 req/s 已超過所有策略的容量；p2c 的 4090 仍有 0.55（把多出來的請求留在 5060 上，讓 4090 不過載）。
- 限制：每點一次、180 秒；格點太粗（36 與 42 之間沒有量）；ν 而非 μ 解的 LP；暫用的 SLO。

下一步（建議）：在 33–42 之間加密格點、每點重複 3 次（不同種子），才能分辨 weighted、lp、p2c 的差別；全部 12 + 3 張卡的版本要 13 個節點。

## 2026-12-07 對齊 HackMD 12/06 計畫書：第一階段的量測工具、第二階段的路由策略

HackMD 12/06「實作與實驗計畫書」是第一、二階段的正式定義；逐項對照在 `docs/status.md`。

**Phase 0（前作）**：Mélange（arXiv 2404.14527，讀了摘要）已經實測發現「請求大小、速率、SLO 會改變哪種 GPU 最划算」，
所以「SLO 下異質性跟長度有關」不是新發現。這裡主張的是機制（10.2）、量測前寫定的預測（S1–S3）、固定機群的 goodput 與線上路由。
Ray 2.60 內建 `KVAwareRouter`（Dynamo）與 `PrefixCacheAffinityRouter`，已涵蓋 HackMD 2.2、2.3 情境 A 的同質版本（`docs/status.md`）。

**Phase 1（寫定，還沒有任何 C 的資料）**：
- `analysis/estimate.py` D18–D20：HackMD 的 p95 SLO、容量搜尋、長度分桶。
  D18(b) 的穩定性判準在寫定當天改過一次：只看斜率 > 1% 速率時，模擬器上 20 秒的量測把 Poisson 起伏判成不穩定
  （延遲沒有上升卻被判不合格），改成同時要求斜率顯著（> 3 倍 AR(1) 修正的標準誤）。這是在模擬器上發現的，還沒有叢集資料。
- `docs/model.md` 10.2 截止時間餘裕的模型、10.3 預測 S1–S3；`docs/router.md` 第 11 節多路由器的 R-P5。
- 數值檢查：`analysis/test_upper_bound.py` 第 8 項（三向分流 300 例）、第 9 項（10.2 的 A(s)，2000 組參數）。

**描述性（事後）**：用 HackMD 的 SLO 重算 12/03 的多卡結果（`fleet_report.py --hackmd`）：Strict 下 goodput 速率
LP 30、weighted 18、P2C 18、RR 12；Relaxed 下 LP、weighted、P2C 都 36。weighted 在 24 不合格是 2048、3072 分桶的 TTFT p95。
門檻是看過資料後才套上去的，只當 10.2 的假說來源。

**程式（都有不用 GPU 的檢查）**：
- `profiling/capacity.py`（`scripts/profile_incluster.sh MODE=capacity`）；`analysis/fleet_plan.py --capacity`；
  `profiling/fleet.py` 加 `lp_admit`、`--intra`、`hetero`；`scripts/fleet_compare.sh` 加 `LOADS`、`SEEDS` 與新策略名稱。
- `serving/policy.py`：第二階段的策略（`serving/test_policy.py`）；`serving/hetero_router.py` 改用它（`serving/test_hetero_router.py`，本機 Ray Serve，44 秒）。
- Ray 2.60 自訂路由器的兩個坑（都在本機測試時發現）：
  1. 預設的送出路徑（沒開 strict max_ongoing）不會呼叫 `on_request_routed`，只會呼叫 `on_request_completed`；所以在選定時記帳、重試時撤回。
  2. `choose_replicas` 回傳 `[]` 又沒有設 `should_backoff` 時，Ray 立刻重試、不讓出事件迴圈，完成的回呼跑不到，閘門卡死；改成等完成事件（最多 50 ms）。
- `serving/fake_vllm.py`：vLLM 模擬器（continuous batching、chunked prefill、KV block、recompute 搶佔），只用來檢查工具。
  模擬器上 `capacity.py` 收斂（分桶 3072、--speed 4：Strict C ≈ 10.7、Relaxed ≈ 12.5 req/s）；`fleet.py` 五種策略都能端對端跑完。
  **模擬器的數字不是數據**，結果不進版控（`results/emulator/`）。

**下一步（叢集）**：`docs/status.md` 最後的指令：先量兩種卡的 C（判 S1、S2），再跑卡數配置 × 負載比例 × 3 個種子（判 S3）。

### 2026-12-07 獨立審查（Phase 2）與修正

一個沒看過推導的 agent 對 10.2–10.3、D18–D20、新程式與 `docs/router.md` 第 11 節做了對抗式審查：9 個 WRONG、7 個 GAP。全部在任何 $C$ 的資料前處理：

| # | 審查發現 | 處理 |
|---|---|---|
| W1 | `hetero` 超載時，在閘門等到結束的請求沒寫進 CSV，報表會判合格（重現：608 筆到達只寫了 122 筆，判 PASS） | 請求一到就先登記；`fleet_report` 遇到 `n_unsent > 0` 判無效；回歸測試 `analysis/test_capacity.py` 第 5 項（1154 筆全部寫入） |
| W2 | 10.2 的使用率寫成 $\lambda s$；batching 下 $\nu\ne1/s$（反例算出 $C>\nu$） | 改成 $\rho=\lambda/\nu$、$C=\nu\,h(D/s-1)$、$r=(\nu$ 比$)\cdot A$ |
| W3 | Ray 路由器：選定後被取消的請求沒有完成回呼，in-flight 永遠不扣，閘門最後會永久關閉 | 每次選卡時清掉已取消的；單元測試 |
| W4 | 路由器的分桶用「最近的代表值」，邊界 512/1152/2304，跟 D20 的 512/1024/2048 不同 | `HeteroPolicy(upper=...)`，plan 帶 `bucket_upper` |
| W5 | `capacity.py` 接著跑時會相信中斷的量測（少了最慢的請求） | 要求 meta 有結束時間、列數 = 請求數 |
| W6 | 10.2 的極限錯（Poisson 到達時 $s\to D$ 的容量不是 0）；單調性猜想有反例（M/D/1、速度比 1.2） | 改寫；給充分條件（$h$ 的彈性不增）；我們的速度比 3.8 在相關範圍內是遞增的（重跑審查的腳本確認） |
| W7 | 12/03 的描述：weighted 在 24 只有 3072 不合格；LP 同時讓 5060 只收單一類別，兩個原因分不開 | 改 10.2、`docs/status.md`、`docs/overview.md` |
| W8 | p95 線性內插碰到 ∞ 得到 nan；沒有請求的量測讓 `validity` 當掉 | 失敗算 1e9 秒；空的判無效；測試 |
| W9 | 被拒絕的舊嘗試晚到的完成回呼會扣掉重試的記帳 | 只扣記在同一台的；單元測試 |
| G10 | S3 的工具跟文字不一致（weighted 該用 ν、判定該用 D18、D2、缺種子、四個配置怎麼合併、格點太粗） | `fleet_plan --nu`；`fleet_report --hackmd` 改用 D18 與 D2；S3 改寫成 1.1 倍格點、四個配置都要過 |
| G11 | `lp_admit` 在 p95 判準下一定不合格；λ = 0 的類別被記成全退回 | 退回的變體改用 Q5（goodput、token goodput，描述性）；λ = 0 不算退回 |
| G12 | C = 0 時搜尋一路往下到 0.0002 req/s；Relaxed 拿不到量測 | floor = 20 / (duration − warmup)、每個 SLO 最多 12 個速率、`converged` 欄位 |
| G13 | 穩定性檢定的誤判率高於名目（M/M/1 使用率 0.95 時 8.7%） | 只因不穩定而不合格時換種子重跑確認 |
| G14 | S1、S2 的門檻太鬆（模型預測 4.1 倍，1.3 倍幾乎一定過） | S1 改 ≥ 2.0、S2 改 ≥ 1.5 倍，加 S1b（是 TTFT 先超標） |
| G15 | 閘門會讓長請求一直被插隊；主卡型每次重試重抽 | 每個主卡型一條先到先服務的隊伍；每筆只抽一次主卡型 |
| G16 | 第 11 節的式子與模擬程式不一致、沒有 $E[X^2]$、沒算傳送延遲與時鐘差、R-P5.1 沒有指定統計量 | 補上；R-P5.1 在兩個統計量、兩個負載下結論相同（失敗） |

沒處理的 NIT：溢流的目標池沒有遲滯（可能在 lo 附近來回）；`ttft_est` 也算進正在 decode 的請求的輸入（高估，偏保守）。

**多路由器模擬（`analysis/multirouter_sim.py`，用的就是 `serving/policy.py`）**：R-P5.2 通過、R-P5.1 的「合併估計讓閘門安全」不通過，結果在 `docs/router.md` 11.1。

## 2026-12-08 校準過的 vLLM 步進模型（twin）：量 $C$ 之前先預測（`docs/twin.md`）

**Phase 0**：多路由器租約（demarcation protocol / escrow 那一類）先不做：只有在路由器之間 RTT 很大（WireGuard 135 ms）而且 ingress replica 不只一個時才需要；
Ray 2.60 的實驗性 `CapacityQueue` 是集中式、計數的版本，hostNetwork 下每次 0.2 ms，夠用。改做「量 $C$ 之前先預測」：
前作 Vidur（arXiv 2405.05465）要 operator 級的 GPU profiling；我們只有黑盒的 client 端掃描。

**Phase 1**（`docs/twin.md` 第 0–3 節，校準前寫定）：5 個參數的步進時間 + `fake_vllm.Engine` 的排程；固定點線性化 + NNLS 校準；T1–T4 的判準。

**Phase 2（程式）**：`fake_vllm.Engine.step_plan` 改成增量計算 KV block（原本每給一個 token 就重算一次，O(n²)），
跟舊版在隨機負載下逐步比對（40 × 400 步、搶佔 > 100 次）完全一樣；`twin.py selfcheck`：每筆 TTFT、TPOT 都等於 $\theta\cdot\Delta G+o$，c=1 跟手算一樣。

**結果與審查**（`docs/twin.md` 第 4–5 節）：
- v1（閉迴路校準）：T2、T3 照原判準通過。
- 獨立審查：2 個 WRONG、9 個 GAP。
  - 最重要的是 T2 有一部分不是留出、T3 沒有區分力而且停在門檻邊緣。
  - 另外抓到 `capacity.py` 的程式錯誤：「每個 SLO 12 次」被算成兩個 SLO 合計，Relaxed 會停在半路。叢集量測前修好，並加了測試。
- 第一個修訂（照實測送出時間的 open-loop 校準）失敗：飽和點臨界負載，迭代來回。已刪除。
- 第二個修訂（閉迴路 + 兩條排除規則，寫定後才跑）→ v2。依事先寫定的規則（只看開發資料）選 v2。
  - v2 T2 通過：外插的 TTFT 比飽和基準好，×1.21 vs ×2.60。
  - **v2 T3 不通過**：5/8、7/8；錯的是 weighted@12 的 2048 分桶，0.509 vs 0.5。±3% 就翻轉。
- 結論：twin 的 p95 大致準到 20%，但不能判斷離門檻 10% 內的格子。
- T4 用 v2 的預測公布（全部收斂），加了 0.7·ν̂ 的對照。
- twin 預測 S1 的單調性會失敗（5060 的 B1、B2 在 Strict 下 TPOT 先超標）；S1b、S2 成立。

**流程上的教訓**：
- T3 的判準寫在「判定」層級，大多數格子離門檻很遠，誰都判得對。下次用連續誤差，或只算門檻附近的格子。
- 「排除規則」第一版沒先對開發資料看選到哪些點，就寫進文件。這次在擬合前發現並修正，沒有影響結果；以後先看再寫定。

## 2026-12-10 逐條對照 HackMD 12/06，補齊沒做的部分；2.3 的預測（量之前寫定）

HackMD 最後修改 2026-12-06 22:36（+08），內容跟 12-07 對齊時相同。這次逐條對照**程式**（不是對照 `docs/status.md`），找到 6 個缺口：
2.3 情境 A、B 都沒做；2.4 沒有輪詢 /metrics、preemption 增加時沒有調降；2.1 的反向填補沒看即時 KV，而且多了 HackMD 沒有的遲滯；
2.1 沒有 `ray.nodes()` 的卡型；1.3 主實驗的指令是自己的 S3（`lp` 對 `weighted`、0.3 × 1.1^k 負載），不是 HackMD 的 4 組對照、5 個負載；
1.3 少了 Ray 內建 `PrefixCacheAffinityRouter` 的對照組。全部補上（`docs/status.md` 的表），S3 改列為額外。

**資料（Phase 3）**：ShareGPT V3（HackMD 列的 `anon8231489123/ShareGPT_Vicuna_unfiltered`），sha256 跟 Hugging Face 的 LFS oid 一致（`35f0e213…`）。
94145 筆中，在 4096 token 內至少 2 輪的 39610 筆；抽 3000 筆（seed 0）：平均 4.58 輪、prompt p50 / p90 = 673 / 1812 token、回答平均 294 token。
token 數用字元數 / 4（HackMD 2.1 的估法），英文約 ±20%；只影響長度分布，不影響前綴關係。
多輪負載的下一輪帶 vLLM 真的生成的 token，所以 vLLM 的快取命中「上一輪的 prompt + 回答」；路由器照 HackMD 只在 `on_routed` 記 prompt，
所以 $L_{\text{cached}}$ 是下界（少了上一輪的回答），2.3 B 的估計偏向遷移。

**本機檢查（假 vLLM，不是數據）**：`serving/test_policy.py`（2.1 反向填補的 KV 檢查、2.3 A/B、LRU、preemption 回饋）、
`serving/test_hetero_router.py`（Ray Serve 端對端）、`fleet.py` 的 7 種策略 × 單輪 / 多輪都跑完、沒有請求遺失；
`fleet_report.py` 改成照分桶統計後，重算 12/03 的結果，共同欄位跟 commit 的 `summary.csv` 完全一樣。

**2.3 的預測（Phase 1，叢集結果出來前寫定）**：
- 無排隊時，留守的條件化簡成 $L_{\text{cached}}/L_{\text{in}} > 1 - \text{prefill}_{5060}/\text{prefill}_{4090} \approx 0.737$（預設的 prefill 速度）。
  `profiling/sharegpt_sessions.json` 裡，長度跨分桶的輪次占 40.2%，其中只有 20.3% 的上一輪 prompt 占這輪的比例超過 0.737（全部輪次是 35.0%）。
- **P23-1（情境 B 的機制）**：`hetero` 在多輪負載、50% $\Lambda_{\max}$ 時，`route` 含 sticky 的筆數 / 含 sticky 或 migrate 的筆數落在 [0.15, 0.40]；
  120% 時比 50% 高（4090 排隊讓 $\text{Cost}_{\text{migrate}}$ 變大）。不在區間、或 120% 沒有比較高 → 成本模型（或 $T_{\text{queue}}$ 的估法）不成立。
- **P23-2（情境 B 的效果）**：`route` 含 sticky 或 migrate 的那些輪次，100% 與 120% 負載下，`hetero` 的 TTFT 中位數不高於 `hetero_nosticky` 的 1.1 倍。
  高於 → 留守在實機上比預估差（例如 5060 的快取已被淘汰）。50% 時不判定（預期差不多）。
- **P23-3（情境 A）**：每個負載下，vLLM 的前綴快取命中率（各台 `prefix_cache_hits_total` 增量 / `prefix_cache_queries_total` 增量）：
  `hetero` > `hetero_noprefix`、`prefix` > `p2c`。不成立 → 路由器端的 LRU 跟 vLLM 實際的快取對不上。
- 都是單一種子、描述性的判定；P23-2 不顯著時照實寫「分不出來」。

### 2026-12-10 獨立審查（Phase 2）與修正

審查（只給程式與 HackMD 原文，不給結論）找到 4 個 WRONG、5 個 GAP。全部處理：
- WRONG：Ray 2.60 **預設**開 strict max_ongoing（Ray Client 裡才關），replica 接受時會呼叫 `on_request_routed`，被拒絕的嘗試也會呼叫一次
  `on_request_completed`；原本的 docstring 寫反了，前綴在選定時就記，被拒絕的嘗試留下假的快取。改成 strict 時只認接受的那台、
  前綴在 `on_request_routed` 才記（HackMD 2.3 的原文），`test_hetero_router.py` 端對端通過（本機就是 strict 模式）。
- WRONG：遷移到 4090 後，後續輪次還拿舊的 5060 前綴比、而且遷移成本假設 4090 全部重算，會被拉回 5060。改成 g 池已有一樣長的快取就不做 B，
  遷移成本用目標卡自己的快取（4090 沒有快取時就是 HackMD 的式子）。這也讓 P23-1/2 的 B 類輪次只算真的「前綴在慢卡」的輪次。
- WRONG：新節點的 replica 查不到卡型時 `primary()` 會 TypeError。改成重查 `ray.nodes()`（最多每 10 秒），還是不知道的不參與路由。
- GAP：閘門沒看 `kv_cache_usage_perc`（HackMD 2.4 第 3 點）→ 加上（≥ 75% 或剩餘 KV 放不下就不收，空的卡照收）。
- GAP：多輪負載是閉迴路，實際速率低於名目、而且跟策略快慢有關 → 先暖身 60 秒、報表加 `rate_real`；LOADS 對多輪對話是名目值（P23 的判定用名目負載，報表附實際速率）。
- GAP：同速率的各策略共用種子、prompt 一樣，前一次 run 的快取可能被下一次命中 → prompt 內容依輸出檔名加鹽（到達與思考時間仍相同）。
- 照實記錄、沒有改的：預算預設 = KV 的 75%（HackMD 要甜蜜點，等 1.1）；Ray 版拿不到 /metrics（`LLMServer.record_routing_stats` 不回報）；
  `hetero_stats` 的 migrate 等計數含閘門重試（看每筆的 `route` 欄）。
