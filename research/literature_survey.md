# HeteroServe 文獻調查

調查日期：2026-11-20
範圍：SLO 感知的 LLM 推論排程、異質 GPU serving、多 replica 路由與延遲預測、尾延遲 / 風險估計、工程實作相關（Ray Serve、vLLM、HAMi、Blackwell）。

> **可信度說明**：本文件主要依據論文摘要、arXiv 頁面與搜尋摘要整理，**大多數論文沒有讀全文**。表中的效能數字都是作者自己報告的，基準與負載不同，不能直接互相比較。標記 ✅ 的是有實際讀過摘要或首頁原文的；其餘請在引用前再讀一次原文。

---

## 0. 重點結論（先讀這段）

1. **「異質 GPU + 延遲預測 + 路由」這個方向已經有人做了**，而且是 2026 年的新論文，必須在 proposal 的 related work 正面處理：
   - **Lodestar**（arXiv 2606.00946，2026/05）✅：線上學習的 LLM router，預測每個 (請求, instance) 配對的 reward（例如 TTFT），**明確支援並評估異質加速器**，報告異質叢集上 TTFT 最多降低 4.38×。
   - **GoodServe**（arXiv 2605.16867，2026/05）：在異質資源上做以 deadline 為導向、全域協調的 SLO 自適應路由，主張「把寬鬆 SLO 的請求送到弱卡，保留強卡給嚴格請求」。
   - **AIBrix v0.4.0 的 SLO routing**：開源、已上線的功能，針對異質 GPU 叢集，依 profiling 結果做 `slo-pack-load` / `slo-least-load` 等路由。
   - **QUARTZ**（ACL Findings 2026）✅：預測 service time 的**分位數**（不是點估計），用來做 TTFT SLO 導向的路由與排隊。
2. 因此 HeteroServe 的新意**不能只是**「GPU-aware + token-weighted queue + SLO routing」。比較站得住的差異點：
   - **校準過的 SLO 違反機率**：QUARTZ 做分位數、Lodestar 做 reward 預測，但目前沒找到「對每筆請求估計違約機率並驗證校準品質（reliability diagram / ECE）」的路由論文。
   - **消費級 GPU、VRAM 差 3 倍（8 GB vs 24 GB）**：5060 的瓶頸很可能是 KV Cache 容量而非算力，這跟現有論文用的 A10/L20/A100/H100 組合不同。容量限制（$M_g$）會主導排隊行為，這是一個具體可量測的場景差異。
   - **兩層排隊分開建模**（Ray Serve router 層 vs vLLM engine 層）。
   - **在真實 Ray Serve 上實作**，並以 Ray 現有的 P2C / PrefixCacheAffinityRouter 為 baseline。
3. **Baseline 要補強**：除了 P2C，至少要加 AIBrix 的 SLO routing 想法（profiling-based）、Llumnix 類的負載均衡，以及（若有開源）Lodestar。
4. **工程風險確認**：社群回報官方 vLLM 映像在 RTX 50 系列（sm_120）曾出現 `no kernel image` 錯誤，需要自建或找支援 sm_120 的映像；HAMi 與 vLLM `gpu_memory_utilization` 的互動也沒有官方文件。

---

## 1. SLO 感知的排程（單叢集 / 同質為主）

| 系統 | 出處 | 核心想法 | 跟 HeteroServe 的關係 |
|---|---|---|---|
| **DistServe** | OSDI '24 | prefill / decode 分離到不同 instance，以 goodput（符合 TTFT+TPOT SLO 的吞吐）為目標 | 提出 goodput 指標，本專題沿用 |
| **Splitwise** | ISCA '24 | 同樣是 prefill / decode 分離，並把兩階段放到不同硬體 | 「不同階段適合不同 GPU」的早期論證 |
| **Llumnix** | OSDI '24 | 在 vLLM instance 之間做執行期請求遷移，處理隔離、碎片、優先權 | 動態負載均衡 baseline |
| **QLM** | arXiv 2407.00047 | 用虛擬佇列與請求群組做 SLO 導向的佇列管理；作者報告 SLO 達成率 +40–90% | 「佇列管理」角度最接近；有提到異質 GPU |
| **Aladdin** | arXiv 2405.06856 | 在 SLO 限制下聯合做請求放置與資源擴縮 | 偏 capacity planning |
| **SLOs-Serve** | arXiv 2504.08784 | 多 SLO 的服務；以 90% SLO 達成下的每 GPU 最大負載為容量指標 | 容量指標定義可參考 |
| **SLO-Aware Scheduling for LLM Inferences** | arXiv 2504.14966 | 以模擬退火決定請求優先序；報告 SLO 達成率比 vLLM 高最多 5× | engine 內排序，非跨 replica 路由 |
| **SCORPIO** | arXiv 2505.23022 | 異質 SLO（不同請求不同 SLO）；TTFT Guard + TPOT Guard、credit-based batching | 混合 SLO 等級的實驗設計可參考 |
| **TaiChi** | arXiv 2508.01989 | 統一 prefill-decode 聚合與分離，以 goodput 最佳化 | 背景 |
| **Andes** | arXiv 2404.16283 | 以使用者體驗（QoE）定義串流文字服務品質 | TPOT/QoE 指標的另一種定義（未在本次搜尋中直接驗證） |

## 2. 異質 GPU 上的 LLM serving

| 系統 | 出處 | 核心想法 | 跟 HeteroServe 的關係 |
|---|---|---|---|
| **Mélange** | arXiv 2404.14527 | 用 ILP 決定最省錢的 GPU 型號組合；作者報告成本最多省 77% | 「配置」問題，不是即時路由；可借用「不同請求長度適合不同 GPU」的分析 |
| **Helix** | arXiv 2406.01566（CMU） | 把異質 GPU 上的 serving 建成 max-flow / MILP，聯合決定模型放置與請求排程 | 偏離線最佳化 + 模型切分 |
| **HexGen / HexGen-2** | arXiv 2311.11514 / 2502.07903 | 非對稱 tensor/pipeline 平行；HexGen-2 加上 prefill/decode 分離 | 針對大模型切分到多張異質卡；本專題每卡一份完整模型，問題不同 |
| **ThunderServe** | MLSys '25（arXiv 2502.09334） | 雲端異質 GPU 上的兩層排程，把 GPU 分配給 prefill / decode | 背景 |
| **Demystifying Cost-Efficiency over Heterogeneous GPUs** | ICML '25（arXiv 2502.00722） | 量測不同 GPU 組合的成本效益 | 可用來支撐「異質叢集很常見且值得研究」的動機 |
| **GoodServe** | arXiv 2605.16867 | 異質資源上以 deadline 為導向的全域協調路由；4 GPU 測試中 oracle goodput 7.51 vs least-request 4.75 | **直接競爭者**，需讀全文比較 |
| **AIBrix heterogeneous GPU / SLO routing** | AIBrix 文件（v0.4.0，experimental） | 依 profiling 做 SLO 路由：`slo-pack-load`、`slo-least-load`、`slo-least-load-pulling`；測試用 A10 + L20 | **開源可比較的 baseline**，而且也是 K8s 上的 vLLM |

> 觀察：既有異質 GPU 研究大多用資料中心卡（A10、L20、A100、H100），而且多半在處理「大模型怎麼切」或「買哪些卡」。**每張卡都放完整小模型、消費級卡 VRAM 差距大、重點在即時路由** 的設定比較少見。

## 3. 多 replica 路由與延遲預測

| 系統 | 出處 | 核心想法 | 跟 HeteroServe 的關係 |
|---|---|---|---|
| **Lodestar** ✅ | arXiv 2606.00946（2026/05，Lim et al.） | 線上學習的 reward predictor，依叢集快照（instance 狀態、請求特徵、觀測效能）預測每個 instance 的 TTFT 等；約 5 分鐘學會；異質叢集 TTFT 最多降 4.38× | **最直接的競爭者**。它預測點估計 / reward，HeteroServe 可主打違約機率與校準 |
| **Astrolabe** | arXiv 2508.03611 | 隨機抽兩個 instance，問各自的預測 sidecar，送到預測較快的那個（prediction-guided P2C） | 跟本專題 ablation 中「P2C + 預測」非常接近，應列為 baseline 或對照 |
| **PreServe** | arXiv 2504.03702 | 階層式預測：預測各 instance 的短期負載，路由時同時考慮目前與預期負載 | 預測負載的另一種做法 |
| **Intelligent Router for LLM Workloads** | arXiv 2408.13510 | 主張跨 instance 的負載均衡比單 instance 最佳化更能降延遲；用學習方法路由 | 動機支撐 |
| **Multiplicative KV-aware routing** | arXiv 2603.15202 | instance 分數 = KV 指標（新 prefill token 數）× 負載指標（batch size） | 簡單有效的 token-aware baseline |
| **LARRY** | arXiv 2410.17840 | engine 內依預期資源用量與負載重排佇列 | engine 層，與路由互補 |
| **Ray Serve PrefixCacheAffinityRouter** | Ray 2.49+ 文件 / Anyscale blog | 字元級 prefix tree 估計各 replica 快取內容，送到最長共同前綴的 replica；無效時退回 P2C。另有 KV-event-aware 與 token-load-aware 選項 | **本專題實作平台上現成的 baseline**；custom request router API 仍是 experimental |
| **llm-d / Gateway API Inference Extension** | Red Hat / K8s SIG | EPP（External Processing Pod）依各 vLLM replica 的 KV cache 索引路由 | K8s 原生的另一條路線 |
| **vLLM production-stack** | vLLM 專案 | KV cache 導向的路由，計畫重用 AIBrix 元件 | 背景 |

## 4. 延遲建模與模擬

| 系統 | 出處 | 核心想法 | 跟 HeteroServe 的關係 |
|---|---|---|---|
| **Vidur** | MLSys '24（arXiv 2405.05465），Microsoft | 少量 operator profiling + 預測模型，模擬 TTFT、TBT、throughput；作者報告誤差 < 9%；開源 | 可借用「operator-level profiling → 預測」的方法建 Latency Predictor；也可當離線模擬器做大規模實驗 |

## 5. 尾延遲與風險感知排程（對應 V3）

| 系統 | 出處 | 核心想法 | 跟 HeteroServe 的關係 |
|---|---|---|---|
| **QUARTZ** ✅ | ACL Findings 2026（Liu et al.，浙江大學） | 用 router 可見的輕量特徵（prompt 長度、cache 命中、解碼參數）預測 service time **分位數**，路由到預測尾部完成時間最小的 worker，並做 SLO 導向的准入與排隊；實作在 SGLang | **V3 最接近的前作**。差異：它處理異質**負載**，本專題處理異質**硬體**；它用分位數，本專題要做校準過的違約機率 |
| **MAPS** | arXiv 2609.15359 | 用 conformal prediction 把輸出長度點估計變成區間，偏向懲罰低估 | conformal 方法可直接借用到 V3 |
| **Tail-inflated expectation** | arXiv 2604.00499 | 用 log-t 分佈擬合輸出長度，以尾部膨脹的期望值做 SJF | 長度分佈建模 |
| **Beyond Prediction: Tail-Aware Scheduling** | Microsoft Research / arXiv 2606.18431 | 主張預測式排程在分佈偏移下脆弱；改用 soft priority boosting | **反方觀點**，論文中要討論預測失準時的退化 |
| **WISP** | arXiv 2601.11652 | 平均延遲預測準確仍需 guard time 才能避免尾部違約 | 支持「只預測平均不夠」的論點 |
| **Tempo** | arXiv 2504.20068 | 混合 SLO；保守排程能避免違約但會犧牲其他請求的資源 | 風險門檻的取捨 |

## 6. 輸出長度預測

| 系統 | 出處 | 核心想法 |
|---|---|---|
| **Learning to Rank** | NeurIPS '24（arXiv 2408.15792，Fu et al.） | 不預測精確長度，改預測相對排序（ListMLE），近似 SJF/SRTF |
| **S³** | （由上文引用） | 用 DistilBERT/OPT 把長度預測當分類問題 |
| **PARS** | arXiv 2510.03243 | pairwise learning-to-rank，整合進 vLLM；指出精確長度預測仍然誤差大 |

> 對本專題的啟示：$L_{out}$ 不可能準確，V2 可先用資料集分佈或簡單分類器，V3 把長度不確定性納入違約機率估計，這正好是做「機率」而非「點估計」的理由。

## 7. 工程實作相關

### 7.1 vLLM on RTX 5060（sm_120 / Blackwell）
- 社群回報官方 PyPI wheel 與 Docker 映像在 RTX 50 系列曾出現 `no kernel image` 錯誤（[vLLM issue #35432](https://github.com/vllm-project/vllm/issues/35432)、[v0.9.0 on 5090](https://discuss.vllm.ai/t/docker-image-vllm-vllm-openai-v0-9-0-doesnt-work-on-5090/761)）。
- 常見解法是用 CUDA ≥ 12.8、`TORCH_CUDA_ARCH_LIST="12.0"` 從原始碼建置。
- 最接近的是 RTX 5060 Ti 的回報（vLLM 0.17，WSL2）：FlashAttention 不支援 sm_120，要改用 Triton attention；AWQ 需搭配 bfloat16（[field report](https://discuss.vllm.ai/t/field-report-awq-on-rtx-5060-ti-sm-120-blackwell-awq-marlin-triton-attn-working/2463)）。
- **影響**：5060 與 4090 用的 attention backend 可能不同，這本身就是延遲差異的來源，profiling 時要記錄 backend。第 1 步冒煙測試要優先確認。

### 7.2 vLLM + HAMi
- 沒有官方文件說明兩者的組合。HAMi 以使用者空間 CUDA API 攔截限制每個 pod 的顯存，但**不切分算力**（多個 pod 共卡時由 driver time-slicing）。
- 社群回報：vLLM 啟動時會檢查可用顯存 ≥ `gpu_memory_utilization × 總顯存`，在共卡時常失敗；HAMi 下這個檢查看到的是 pod 上限還是實體總量，目前不清楚。
- **結論**：維持 proposal 的作法，每個 vLLM pod 獨佔整張卡，並在第 1 步驗證。

### 7.3 Ray Serve custom request router
- Ray 2.49 起支援 custom request router（experimental），可透過 `request_router_class` 設定；文件提供 `LocalityMixin` 等 mixin。
- HeteroServe 的 router 可以繼承這個 API 實作，並直接以 `PowerOfTwoChoicesRequestRouter` 與 `PrefixCacheAffinityRouter` 為 baseline。

---

## 8. 對 proposal 的修改建議

1. **Related work 段落**：新增「異質 GPU 路由」小節，正面比較 Lodestar、GoodServe、AIBrix SLO routing、QUARTZ、Astrolabe。
2. **研究貢獻重新定位**：
   - 主打「校準過的 SLO 違約機率路由」以及「消費級 GPU、KV 容量主導的異質性」。
   - 刪去或弱化「第一個 token-weighted / GPU-aware 路由」的說法。
3. **Baseline 擴充**：P2C、PrefixCacheAffinityRouter（Ray 內建）、prediction-guided P2C（Astrolabe 式）、profiling-based SLO routing（AIBrix 式）；Lodestar / GoodServe 若有開源則加入。
4. **評估新增**：預測失準（分佈偏移）時的退化實驗，回應「Beyond Prediction」的質疑。
5. **V3 方法**：參考 QUARTZ（分位數）與 MAPS（conformal），用 conformal / quantile regression 產生違約機率，並報告校準指標。

## 9. 下一步要精讀的論文（依優先序）

1. Lodestar（arXiv 2606.00946）—— 特徵設計、異質叢集設定、是否開源
2. GoodServe（arXiv 2605.16867）—— 問題定義與本專題重疊程度
3. QUARTZ（ACL Findings 2026）—— 分位數預測器與准入控制
4. AIBrix SLO routing 文件與原始碼 —— 可否直接當 baseline
5. Astrolabe（arXiv 2508.03611）—— prediction-guided P2C 的實作細節
6. Vidur（arXiv 2405.05465）—— profiling 方法，用於 Latency Predictor
7. QLM（arXiv 2407.00047）—— 佇列建模

---

## 參考連結

- Mélange: https://arxiv.org/abs/2404.14527
- Helix: https://arxiv.org/abs/2406.01566
- HexGen: https://arxiv.org/abs/2311.11514 ；HexGen-2: https://arxiv.org/abs/2502.07903
- ThunderServe: https://arxiv.org/abs/2502.09334
- Demystifying Cost-Efficiency over Heterogeneous GPUs: https://arxiv.org/abs/2502.00722
- GoodServe: https://arxiv.org/abs/2605.16867
- AIBrix heterogeneous GPU: https://aibrix.readthedocs.io/latest/features/heterogeneous-gpu.html ；AIBrix paper: https://arxiv.org/abs/2504.03648
- Lodestar: https://arxiv.org/abs/2606.00946
- Astrolabe: https://arxiv.org/abs/2508.03611
- PreServe: https://arxiv.org/abs/2504.03702
- Intelligent Router: https://arxiv.org/abs/2408.13510
- Multiplicative KV-aware routing: https://arxiv.org/abs/2603.15202
- LARRY: https://arxiv.org/abs/2410.17840
- Llumnix: https://arxiv.org/abs/2406.03243
- QLM: https://arxiv.org/abs/2407.00047
- Aladdin: https://arxiv.org/abs/2405.06856
- SLOs-Serve: https://arxiv.org/abs/2504.08784
- SLO-Aware Scheduling for LLM Inferences: https://arxiv.org/abs/2504.14966
- SCORPIO: https://arxiv.org/abs/2505.23022
- TaiChi: https://arxiv.org/abs/2508.01989
- Vidur: https://arxiv.org/abs/2405.05465
- QUARTZ: https://aclanthology.org/2026.findings-acl.1888.pdf
- MAPS: https://arxiv.org/abs/2609.15359
- Tail-inflated expectation: https://arxiv.org/abs/2604.00499
- Beyond Prediction: https://arxiv.org/abs/2606.18431
- WISP: https://arxiv.org/abs/2601.11652
- Tempo: https://arxiv.org/abs/2504.20068
- Learning to Rank: https://arxiv.org/abs/2408.15792
- PARS: https://arxiv.org/abs/2510.03243
- Ray Serve prefix-aware router: https://docs.ray.io/en/latest/serve/llm/prefix-aware-request-router.html
- Ray Serve routing policies: https://docs.ray.io/en/latest/serve/llm/architecture/routing-policies.html
- Anyscale custom routing blog: https://anyscale.com/blog/ray-serve-faster-first-token-custom-routing
- llm-d KV-cache-aware routing: https://developers.redhat.com/articles/2025/10/07/master-kv-cache-aware-routing-llm-d-efficient-ai-inference
- DistServe（OSDI '24）、Splitwise（ISCA '24）、Andes（arXiv 2404.16283）：本次搜尋未直接開啟原文，引用前請確認
