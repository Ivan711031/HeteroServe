# 加深專案的方向：分散式系統的角度（2026-11-24 調查）

> **以 HackMD 為準**：專題的問題與目標以 [vincentCH 的 HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe)（repo 內鏡像 `research/survey_vincentCH.md`）為正確定義。本文件把重點移到分散式，偏離 HackMD 的核心問題；只當附屬題（2026-11-25，見 `research/notes_1124_response.md`）。

依研究流程 Phase 0「列出替代方向，並跟最接近的前作比較」。三份調查（SLO、生態系、學術前作）由不同 agent 完成；關鍵說法已對原始碼或 arXiv 抽查（標 ✔）。**還沒有任何量測資料。**

## 1. 結論

- **現在的貢獻聲明要改**。
  - 第 2 點（兩種卡的門檻定理）作為新意的風險高：fractional knapsack 是教科書內容，而 Demystifying（arXiv 2502.00722）的分數分配已經包含它。
  - 第 3 點的路由器階層必須加入**加權 round-robin**（依容量比例分配，不看類別），它靜態就能達到 $\Lambda_{\text{pool}}$。
  - 「切片幫平均分配」的說法，審查者可以回答「那用加權 round-robin 就好」，一定要跟它比。
- **名稱撞到**：arXiv 2603.12707（2026-03）的系統也叫 HeteroServe（多模態，4090 + A100）✔。建議團隊改名。
- **真正的空缺在分散式的部分**：
  - Ray Serve 不能依請求類別跨卡型分流；
  - 每個路由器（Ray Serve LLM 預設是每個 ingress replica 一個）各自用過時的佇列資訊做路由，只看得到自己上次送請求時的值（細節見 `docs/router.md` 第 1 節）；
  - 進行中的串流請求在 replica 掛掉時沒有救回機制。

  這三件都能在現有的理論上做，而且路由與容錯的大部分開發不需要叢集。
- **建議**：主線做「異質感知的分散式路由器」（方向 1 + 2），加上「進行中請求的容錯」（方向 3）；能耗量測（方向 5）順便做。

## 2. 查證過的生態系事實

| 事實 | 影響 | 來源 |
|---|---|---|
| Ray Serve 2.60 有自訂路由器 API：`RequestRouter.choose_replicas()`（alpha，2.47 起），可讀 replica 的 `node_id`、`replica_metadata`（replica 啟動時回報一次）、`routing_stats`（controller 每 10 秒拉一次） ✔ | 路由器可以知道每個 replica 是哪種卡、KV 容量多少 | `ray-2.60.0` `python/ray/serve/_private/request_router/` |
| 每個 proxy / handle 各有一個路由器；佇列長度是**請求數**（不是 token）。快取在送出時更新成真實值、自己的請求完成時減一並刷新時間，10 秒沒更新才失效（`RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S = 10.0` ✔；2026-11-24 審查後更正） | 多個路由器用過時的資訊各自決定 → 可能一起擠到同一個 replica（herding） | `constants.py:552` |
| Ray Serve LLM 的 `accelerator_type` 只接受內建清單，驗證邏輯 ✔；清單裡沒有 GeForce（調查結果，我沒逐項確認） | 不能用 `accelerator_type` 指定 5060 / 4090 | `llm_config.py:402-410` |
| `build_openai_app` 不允許兩個設定用同一個 model ID | 同一個模型要嘛一個 deployment 跨多種卡，要嘛自己寫 ingress 在兩個 deployment 間分流 | `builder.py` L206（調查結果） |
| Ray Serve 只在**指派時**重試（`ActorUnavailableError`）；已經開始串流的請求不會重送。vLLM 0.29 沒有請求或 KV 遷移；Llumnix 只支援 vLLM 0.18 | 進行中的請求遇到 replica 掛掉會直接失敗 | `router.py` ~L1096（調查結果） |
| Serve 的 autoscaler 依「進行中請求數」、每個 deployment 各自決定；KubeRay autoscaler v2 只看 pending 資源與 worker group 的靜態 `priority` | 兩個控制迴路之間沒有 SLO 訊號，也不知道哪種卡比較划算 | Ray 2.60 docs、KubeRay v1.7.3 types |
| Qwen2.5-1.5B 的 KV：2 × 28 層 × 2 KV heads × 128 × 2 bytes = 28 KiB/token ✔（`kv_capacity.py`） | 2k token 的 context ≈ 56 MiB；1 GbE 約 0.5 秒、10 GbE 約 0.05 秒 | — |

## 3. 前作與剩下的空間

| 前作 | 做了什麼 | 沒做什麼（相對於我們） |
|---|---|---|
| Demystifying（2502.00722）✔ | 異質 GPU（含 4090）的 MILP：買哪些卡、怎麼分配工作類型 | 固定的硬體、線上路由器、8 GB 卡的 KV 飽和、切片 |
| Mélange（2404.14527）、AIBrix GPU optimizer | 依長度區間的 throughput 決定每種卡租幾張 | 固定的硬體；AIBrix 的路由器不看類別 |
| llm-d `context-length-aware` / `accelerator-capability-aware` ✔ | 依 token 數範圍把請求送到不同 pod / 加速器；**範圍由管理者手動標在 label 上**（#1868，2026-07 開、PR #1873 2026-10 合併） | 怎麼選範圍、範圍是否最佳、離上界多遠 |
| Dynamo GlobalRouter | 依 (prompt 長度, TTFT 目標) 查手寫的對照表選 pool | 同上 |
| Hurtado-Lange & Maguluri（2004.00538）✔ | 異質 server 上 power-of-d 一般**不是** throughput optimal，給出充要條件 | LLM、KV 限制 |
| Mitzenmacher（TPDS 2000）、Join-Idle-Queue、LED（2002.08908） | 過時資訊下送給「看起來最閒」的會 herding；兩個隨機選較好的比較穩 | LLM、KV 限制、Ray Serve 的實際快取機制 |
| DLB（Google，2609.21079）✔ | 生成式 AI 的分散式負載平衡，peer probing，異質硬體，正式環境 22 個月 | 我們要先讀它的理論部分，確認重疊多少 |
| Llumnix、SpotServe、KevlarFlow、DéjàVu | 請求 / KV 遷移、故障恢復 | 一般乙太網路、小模型（重算很便宜）、Ray Serve |
| Cake、CacheGen、LMCache | 依頻寬決定傳 KV 還是重算 | 1.5B 模型在 1–10 GbE 上的損益平衡 |
| Knoop & Holtmann（2601.09527） | 5060 Ti 等單卡的每 token 成本與能耗 | 5060 8 GB 對 4090 在服務負載與 KV 飽和下的焦耳/token |

## 4. 候選方向

| # | 方向 | 分散式的重點 | 新意風險 | 需要叢集 | 工作量 |
|---|---|---|---|---|---|
| 1 | **異質感知路由器**：Ray Serve 自訂 `RequestRouter`，一個 deployment 的 replica 散在 5060 / 4090 / 切片上；replica 回報卡型與 `num_gpu_blocks`，路由器依輸入長度與 LP 算出的門檻分類，同類內再看負載；門檻由量到的 ν̂ 線上更新 | 請求路由、負載平衡、用理論上界（Λ_thr）當尺 | 中（llm-d 有機制但門檻手動；我們的差別是門檻怎麼來、KV 限制、離上界多遠） | 開發不用（假 replica），評估要 | 3–4 週 |
| 2 | **過時狀態下的多路由器**：量 1 / 2 / 4 / 8 個路由器（ingress replica）、不同快取時間下的 herding 與尾延遲；改成以 token 計的負載、推送或租約式的狀態 | 分散式狀態、一致性與新鮮度、經典 herding 問題 | 低–中（理論成熟；要讀 DLB） | 開發與大部分實驗可用假 replica | 2–3 週（跟 1 共用程式） |
| 3 | **進行中請求的容錯**：replica 掛掉時，在路由層把「prompt + 已生成的 token」重送到別的 replica，讓客戶端的串流接續；故障注入（刪 pod、關節點）量恢復時間與 SLO 損失；用 28 KiB/token 的模型估「搬 KV 還是重算」 | 故障域、重試的語意（不重複輸出 token）、恢復時間 | 低–中（Dynamo 會重送；我們在 Ray Serve 上做，並量化重算 vs 傳輸） | 開發不用，故障實驗要（只動自己的 pod） | 2–3 週 |
| 4 | **固定硬體上的 SLO 自動擴縮**：Ray 的 application 層 autoscaling policy（2.60 beta）+ KubeRay 的 group priority，依 LP 的邊際價值決定開哪種卡 | 兩層控制迴路、穩定性、反應延遲 | 中（AIBrix / Mélange 是租卡的情境） | 要 | 3 週 |
| 5 | **能耗**：sweep 時同時記錄功耗，算每種卡的焦耳/token | 不是分散式 | 低（描述性） | 要（跟 sweep 一起跑） | 2–3 天 |
| 6 | 跨卡型的 prefill / decode 分離（4090 prefill、5060 decode，KV 走 TCP） | 網路傳輸 | 低，但很可能是負面結果 | 要 | 4 週以上，NIXL / Mooncake 走 TCP 的設定風險高 |

## 5. 建議的組合與順序

1. **現在（不用叢集）**：
   - 用 `profiling/test_sweep.py` 的假 vLLM server 模擬兩種速度的「卡」，在本機的 Ray 上開發方向 1 的路由器與方向 3 的重送；
   - 方向 2 的 herding 實驗大部分也能在本機做。
2. **冒煙測試與 sweep 之後**：用量到的 ν̂ 算門檻，在叢集上比較路由器：P2C（預設）、round-robin、**加權 round-robin**、llm-d 式的固定範圍、PrefixCacheAffinity，以及我們的路由器。目標是看每個路由器落在 Λ_RR、Λ_pool、Λ_thr 之間的哪裡。
3. **故障實驗**（方向 3）：只刪自己的 pod，事先跟管理者說好時段。
4. 方向 5 加在 sweep 裡；方向 4 有時間再做；方向 6 不做。

## 6. 對 Phase 0 的影響（要團隊同意）

- **貢獻聲明改成**：
  - **新方法**：用量測的容量與 LP 推出分流門檻的路由器，以及能承受過時狀態的負載訊號；
  - **新理解**：在 KV 受限的異質 replica 上，多個路由器加上過時資訊要付出多少代價，以及容錯時重算與搬 KV 的損益平衡點；
  - **特性分析**：P1、P2、P5–P7 不變。
- 定理 1 降為工具（給路由器算門檻），不當主要新意。
- 路由器階層加入加權 round-robin；第 7 節的切片結論要跟它比。
- 新的部分照流程先寫理論與預測（Phase 1），再實作。
- 專案改名。

## 來源

- Ray 2.60.0 原始碼（`ray-2.60.0` tag）：`python/ray/serve/_private/request_router/`、`python/ray/serve/_private/constants.py`、`python/ray/llm/_internal/serve/core/configs/llm_config.py`。
- KubeRay v1.7.3、vLLM v0.29.0、AIBrix v0.8.0、llm-d v1.0.0、Dynamo v1.6.2、HAMi v2.9.0 的 release tag 原始碼與文件（生態系調查）。
- llm-d-inference-scheduler issue #1868、PR #1873 ✔。
- arXiv：2502.00722 ✔、2404.14527、2603.12707 ✔、2004.00538 ✔、2002.08908、2609.21079 ✔、2511.00807 ✔、2406.03243（Llumnix）、2311.15566（SpotServe）、2601.22438（KevlarFlow）、2403.01876（DéjàVu）、2410.03065（Cake）、2310.07240（CacheGen）、2601.09527。
- M. Mitzenmacher, "How useful is old information?", IEEE TPDS 11(1), 2000。
