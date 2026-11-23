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
