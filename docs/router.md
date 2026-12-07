# 異質感知路由器與過時狀態（Phase 1：模型、推導、預測）

> **以 HackMD 為準**：專題的問題與目標以 [vincentCH 的 HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe)（repo 內鏡像 `research/survey_vincentCH.md`）為正確定義。本文件的分流比例用 ν 算，跟 HackMD 不符；改用 SLO 下的容量 μ 之前，第 5 節的預測不執行（2026-11-25，見 `research/notes_1124_response.md`）。

2026-11-24 起草，同日依獨立審查修正（見 `docs/research_log.md`）。方向見 `research/directions.md` 的方向 1、2。記號沿用 `docs/model_v2_nu.md`。**沒有任何量測資料。**

## 1. Ray Serve 2.60 實際怎麼路由（讀原始碼，`ray-2.60.0`）

- **預設路由器**是 power-of-two-choices（`request_router/pow_2_router.py`）：隨機挑兩個 replica，選「佇列長度」較短且願意接受的。佇列長度 = replica 上進行中的**請求數**，不看 token。
- **誰在路由**：每個 proxy、每個 DeploymentHandle 各有一個路由器。
  - Ray Serve LLM 的預設 app（`build_openai_app`）：proxy 先把請求交給 OpenAiIngress 的 replica，再由 ingress replica 裡的 handle 路由到 LLMServer。direct streaming 預設關閉（`RAY_SERVE_LLM_ENABLE_DIRECT_STREAMING`，`ray/llm/_internal/serve/constants.py`）。
  - 所以**擋在 LLMServer 前面的路由器數 = ingress 的 replica 數**，不是 proxy 數。
- **佇列長度的快取**：在 Ray Client 之外預設開啟（`default_impl.py:214`，`enable_strict_max_ongoing_requests`）。路由器 $r$ 對 replica $i$ 記一個值與時間戳（`request_router/common.py` 的 `ReplicaQueueLengthCache`）：
  - **送出時**：先把值 +1（`on_send_request`，`router.py:1055`）。replica 接著回傳自己目前真實的進行中請求數（含這一筆），$r$ 用它覆蓋（`on_new_queue_len_info`，`router.py:1068`）。
  - **自己的請求完成時**：值有效才減一，而且 `update()` 會**同時刷新時間戳**（`decrement_queue_len_cache`）。
  - 值超過 10 秒沒被更新就失效（`RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S = 10.0`，`constants.py:552`）。
  - **P2C 怎麼用快取**（`request_router.py` 的 `_select_from_candidate_replicas`）：
    - 兩個候選只要有一個的值有效（而且未滿），就只在有效的候選裡選；
    - 失效的那個在背景探測，結果只寫進快取，不參與這次決定；
    - 兩個都失效時才當場探測。
    - 已滿（值 ≥ `max_ongoing_requests`）也會探測，但 LLM 的預設 $10^9$ 不會遇到。
  - 所以 $r$ 對 $i$ 的認知停在「$r$ 上次送請求給 $i$ 的那一刻」。之後**別的路由器**送去或完成的請求都看不到；$r$ 持續有自己的請求在 $i$ 上完成時，舊值會一直被刷新而不過期。這就是第 4 節的模型。
- **就近路由**：
  - proxy 的路由器預設先試同一個節點上的 replica，只試一次（`RAY_SERVE_PROXY_PREFER_LOCAL_NODE_ROUTING` 預設 1，`constants.py:463`）。
  - DeploymentHandle 預設不做（`_prefer_local_routing = False`，`_private/handle_options.py:21`）。
  - 所以 Ray Serve LLM 的預設 app 在 ingress → LLMServer 這一段**沒有就近路由**。
  - 只有開啟 direct streaming、或 LLM deployment 本身就是 ingress 時，proxy 的就近路由才會作用在 LLM replica 上。這時因為 `max_ongoing_requests` = $10^9$ 不會拒絕，從有 replica 的節點進來的請求一定交給本機的 replica。這只是讀程式碼的推論，**沒有測過**。
  - 同一個 AZ 優先（預設 1）在每個路由器都有，但節點沒有 AZ 標籤時不起作用。
- **自訂路由器**：`RequestRouter.choose_replicas(candidate_replicas, pending_request)` 回傳分層的候選 replica（alpha API）。
  - `RunningReplica.replica_metadata` 是 replica 啟動時用 `record_replica_metadata()` 回報一次的 dict，可以放卡型與 `num_gpu_blocks`。
  - 請求參數在 `pending_request.args` / `kwargs` 裡。
  - **不能加 `FIFOMixin`**：它會把為請求 X 選好的 replica 交給最早在等的請求（實作時踩到，見 `serving/hetero_router.py`）。

## 2. 模型

- 卡型 $g$ 有 $N_g$ 個 replica（共 $N=\sum_gN_g$）；類別 $c$ 占到達的比例 $p_c$；Poisson 到達率 $\lambda$；飽和 throughput $\nu_{g,c}$。
- **類別**：路由器只看得到輸入長度，不知道輸出長度，所以類別 = 輸入長度格點，同一格點內的輸出依推論 1 合併（`merge_classes`）。下面的 $\nu$ 與 $\Lambda$ 都是合併後的值。
- **工作量**：類別 $c$ 的請求在卡型 $g$ 上的工作量 $w_{g,c}=1/\nu_{g,c}$（replica·秒）。A1a、A1b、A5 照 `docs/model_v2_nu.md`。
- **A6（積壓時全速）**：replica 上請求夠多時，每秒處理 1 單位工作量；請求少時可能較慢，因為 batch 不滿。
  - 模擬器用「每個請求的速率 = min(1/n, $\kappa_g$)」表示：$\kappa_g$ 是單一請求能跑多快，$\kappa_g=1$ 就是只有一個請求也全速。

**路由器**

| 名稱 | 規則 | 看不看類別 | 穩定門檻 |
|---|---|---|---|
| RR | 所有 replica 輪流 | 不看 | $\Lambda_{\text{RR}}$（引理 3） |
| WRR | 類型 $g$ 的每個 replica 拿到比例 $\propto 1/L_g$ | 不看 | $\Lambda_{\text{pool}}$（引理 R0） |
| P2C | Ray 預設：隨機兩個、選請求數少的 | 不看 | $\le\Lambda_{\text{P2C}}\le\Lambda_{\text{pool}}$（引理 R4） |
| **SB**（我們的） | 類別 $c$ 以機率 $x_{g,c}$ 選卡型 $g$（$x$ 是 LP 的解），再在同型的 replica 間選 | 看 | $\Lambda_{\text{thr}}$（定理 R1：同型內用 JSW；猜想 R1'：同型內用 P2C） |

SB 的同型內選擇有兩種：
- **JSW**：剩餘工作量最少。需要準確的剩餘工作量，路由器實際上看不到（輸出長度未知、請求已部分完成），所以只是**理論上的對照**（oracle）。
- **P2C**：兩個隨機的同型 replica 中請求數較少的。這是實作的版本（`serving/hetero_router.py`）。

## 3. 結果

**引理 R0（加權 round-robin 達到 Λ_pool）**

- 不看類別的靜態分配，類型 $g$ 的每個 replica 拿到比例 $y_g$，$\sum_gN_gy_g=1$。穩定的條件是對所有 $y_g>0$ 的 $g$：$\lambda y_gL_g<1$。
- 取 $y_g\propto1/L_g$（$L_g=\infty$ 的類型 $y_g=0$），穩定門檻就是 $\sum_gN_g/L_g=\Lambda_{\text{pool}}$。所有類型都是 $L_g=\infty$ 時 $\Lambda_{\text{pool}}=0$。
- 這就是 `docs/model_v2_nu.md` 引理 1b 中「可以達到」那一半，這裡寫成一個具體的路由器。

*證明*：在 $\sum_gN_gy_g=1$ 下最大化 $\min_g1/(y_gL_g)$，要讓所有 $y_gL_g$ 相等。∎

*含意*：WRR 不用切片就能達到任何不看類別的路由器的上界，所以「切片幫 RR」（引理 5）在實務上要跟 WRR 比。

**引理 R4（power-of-d 的上界）**

每筆請求隨機挑 $d$ 個不同的 replica、只從這 $d$ 個裡選的路由器（不看類別），穩定門檻滿足：

$$\Lambda_{\text{P}d}\le\min_{B}\frac{\text{pool}(B)}{q_B},\qquad q_B=\binom{|B|}{d}\Big/\binom{N}{d}$$

$B$ 是任意一組卡型的 replica 聯集，$\text{pool}(B)=\sum_{g\in B}N_g/L_g$。

*證明*：
1. $d$ 個候選都在 $B$ 裡的請求只能送進 $B$。抽候選跟類別無關，所以這些請求是 Poisson 的獨立分流，速率 $\lambda q_B$，類別比例仍是 $p$。
2. 其他請求也可能進入 $B$，只會更多。路由器不看類別，所以進入 $B$ 的請求類別比例都是 $p$。
3. 對 $B$ 套引理 1b：進入 $B$ 的速率必須 $\le\text{pool}(B)$，所以 $\lambda q_B\le\text{pool}(B)$。
4. $B$ = 全部時 $q_B=1$，就是 $\Lambda_{\text{pool}}$。∎

*在我們的叢集*（$d=2$，$B$ = 12 張 5060，$q_B=132/210$）：

$$\Lambda_{\text{P2C}}/\Lambda_{\text{pool}}\le\frac{1.591}{1+0.25\,L_{5060}/L_{4090}}$$

4090 比 5060 快超過 3.49 倍（$L_{5060}/L_{4090}>3.49$）時，這個比值 $<0.85$，`docs/model_v2_nu.md` 的 P4b 原本的區間 $[0.85,1.05]\times\Lambda_{\text{pool}}$ 就不可能通過。P4b 已改成以 $\Lambda_{\text{P2C}}$ 為準（見該節的更正）。

**定理 R1（SB + JSW 的穩定門檻）**

在 A1a、A1b、A5、A6 下，令 $x$ 為 LP 在 $\nu$ 上的最佳解，每個類別對每個卡型的工作量有上限 $w_{\max}$。SB 同型內用 JSW（準確的剩餘工作量）時，對所有 $\lambda<\Lambda_{\text{thr}}$ 都穩定。

*證明*：
1. 對 Poisson 到達做獨立的機率分流，卡型 $g$ 收到的仍是 Poisson，工作量的到達速率是 $\lambda\sum_cp_cx_{g,c}/\nu_{g,c}$。LP 的限制給出 $\Lambda_{\text{thr}}\sum_cp_cx_{g,c}/\nu_{g,c}\le N_g$，所以這個速率 $\le(\lambda/\Lambda_{\text{thr}})N_g<N_g$。
2. **replica 只要有請求就全速**（$\kappa_g=1$，模擬器預設）時：每台的剩餘工作量變化跟 FCFS server 完全相同。JSW 就是中央佇列的 M/G/$N_g$ FCFS，工作量到達速率 $<N_g$ 時穩定。
3. **一般的 A6**（請求少時較慢）：JSW 讓各台的剩餘工作量相差不超過 $w_{\max}$。所以總工作量很大時，每台的工作量都很大，每台都有很多請求，因此全速；第 2 點的論證照樣成立。∎

**猜想 R1'（SB + 同型 P2C）**：同型內改用 P2C（看請求數）時，穩定門檻仍是 $\Lambda_{\text{thr}}$。
- 理由：同型的 replica 相同，power-of-d 對相同的 server 是 throughput optimal（Hurtado-Lange & Maguluri 2020，arXiv 2004.00538）。
- 但該結果的模型（離散時間、單一類別）跟我們不同，所以列為猜想。模擬中成立（第 6 節）。

**引理 R2（容量估計誤差）**

若對所有 $g,c$ 都有 $(1-\varepsilon)\nu_{g,c}\le\hat\nu_{g,c}\le(1+\varepsilon)\nu_{g,c}$（$\varepsilon<1$），用 $\hat\nu$ 解 LP 得到 $\hat x$，則 SB + JSW（用真實的剩餘工作量）對所有 $\lambda<\Lambda_{\text{thr}}(\nu)\,(1-\varepsilon)/(1+\varepsilon)$ 都穩定。

*證明*：
1. LP 的值對容量單調而且一次齊次，$\hat\nu\ge(1-\varepsilon)\nu$，所以 $\Lambda(\hat\nu)\ge(1-\varepsilon)\Lambda(\nu)$。
2. 實際的工作量到達速率是 $\lambda\sum_cp_c\hat x_{g,c}/\nu_{g,c}\le(1+\varepsilon)\lambda N_g/\Lambda(\hat\nu)$。
3. 當 $(1+\varepsilon)\lambda<\Lambda(\hat\nu)$ 時它 $<N_g$，再套 R1 的第 2、3 點。∎

（審查用 3000 個隨機 LP 例子檢查，沒有違反，而且下界是緊的。）

**準確值**：給定 $\hat x$ 與真實的 $\nu$，SB + JSW 的門檻是

$$\lambda_{\max}(\hat x)=\min_g\frac{N_g}{\sum_cp_c\hat x_{g,c}/\nu_{g,c}}$$

R-P2 用這個值，不用 R2 的下界。

**命題 R3（知道輸出長度的價值）**

- 只看輸入長度時，SB 的門檻是合併後問題的 $\Lambda_{\text{thr}}$；知道輸出長度時是原問題的 $\Lambda_{\text{thr}}$。
- 由推論 1，合併後的分配是原問題的可行解，所以前者 $\le$ 後者。
- 兩者的差就是「預測輸出長度」最多能帶來的容量增益，可以在跑實驗前從 $\hat\nu$ 算出（描述性結果）。

## 4. 過時狀態下的多個路由器

**模型**：
- $R$ 個路由器（在 Ray Serve LLM 的預設 app 裡 = ingress 的 replica 數），各自收到 $\lambda/R$ 的 Poisson 到達。
- 路由器 $r$ 看到 replica $i$ 的負載是 $v_{r,i}=q_i(\tau_{r,i})-d_{r,i}$：
  - $\tau_{r,i}$ 是 $r$ 最後一次送請求給 $i$（或探測 $i$）的時間，$q_i(\tau_{r,i})$ 是那時的真實請求數；
  - $d_{r,i}$ 是之後 $r$ 自己的請求在 $i$ 上完成的數量（下限 0）。
- 值在最後一次更新（送出、探測、自己的請求完成）後 $T$ 秒失效。Ray 是 $T=10$ 秒；$T=0$ 代表每次都重新探測。
- P2C 用快取的規則照第 1 節：有有效值的候選優先，失效的在背景探測。
- 過時的程度大約是「$r$ 多久送一次請求給 $i$」，約 $RN/\lambda$ 秒，$R$ 越大越舊。只有一個路由器時，所有流量都是自己的，有效的值永遠準確（`test_routesim.py` 檢查）。

**機制**：
- 其他路由器在 $r$ 上次送給 $i$ 之後送出的量，$r$ 都看不到，所以一個剛被別人塞滿的 replica 在 $r$ 眼中還是閒的。
- 經典的分析（Mitzenmacher, TPDS 2000，用分析與模擬）顯示：過時資訊下送給「看起來最閒」的會 herding，只比較兩個隨機的則穩健得多。但它的模型是定期更新的公告欄，跟 Ray 這種每個路由器各自的快取不同。

**要回答的問題**：
1. 在 $R\in\{1,2,4,8\}$、$T\in\{0,10\}$ 秒下，P2C 的尾延遲與負載不均有多嚴重？
2. 異質卡會不會讓情況更糟？
3. 推送式更新（replica 每 $\Delta$ 秒把負載推給所有路由器）能消掉多少？
   - 依工作量的 P2C 只在 $T=0$ 或推送時比較：模擬器的快取值不會隨服務進度遞減，會冤枉它。

## 5. 預測（數值在模擬器用量到的 ν̂ 與 κ 算出並 commit 後、任何路由實驗前填入，之後不改）

**前置**：
- 用 sweep 在 c=1 時的延遲校正 $\kappa_g$：$\kappa_g$ = 中位數$_c$ [ $(1/\hat\nu_{g,c})$ / 單筆延遲 ]。
- 審查發現 R-P3 的效果對 $\kappa$ 非常敏感：toy 例子裡，$T=10$ 對 $T=0$ 的 P99 比值在 $\kappa=1$ 時約 2.1，$\kappa=1/8$ 時約 1.3（`test_routesim.py` 的描述性輸出）。

**預測**：
- **R-P1（R1'）**：在叢集上，SB（同型用 P2C）的最大穩定到達率（`docs/model_v2_nu.md` 第 4 節的定義）落在 $[0.85,1.05]\times\Lambda_{\text{thr}}(\hat\nu)$。
  - **對照組**：Ray 預設的 P2C，上界 $\Lambda_{\text{P2C}}(\hat\nu)$（引理 R4）；以及 WRR，$\Lambda_{\text{pool}}(\hat\nu)$。
  - **非平凡性**：$\Lambda_{\text{thr}}/\Lambda_{\text{pool}}\ge1.05/0.85=1.235$ 時才能跟 WRR 區分；跟 P2C 比要求 $\Lambda_{\text{thr}}/\Lambda_{\text{P2C}}\ge1.235$。跑之前先算出來，不到就判定無法區分。
- **R-P2（估計誤差）**：
  - 把 $\hat\nu$ 刻意乘上 $(1\pm0.2)$（每個 (卡型, 類別) 獨立抽正負號，抽法事先固定）再算 $\hat x$。
  - 預測最大穩定到達率落在 $[0.85,1.05]\times\lambda_{\max}(\hat x)$，其中 $\lambda_{\max}$ 以 $\hat\nu$ 當真實容量計算（第 3 節的準確值）。
  - 這同時依賴 R1'。
- **R-P3（herding）**：
  - 條件：$R=8$、負載 = 0.8 × 模擬器算出的 $T=0$ 時 P2C 的最大穩定到達率。量之前先在叢集上確認 $T=0$ 與 $T=10$ 在這個負載下都穩定。
  - 預測：$T=10$ 對 $T=0$ 的 P99 延遲比值落在模擬器給的區間（至少 5 個 seed 的範圍，再放寬 ±15%）。
  - **對照組**：「過時資訊沒有影響」，比值 ≈ 1。若模擬器的區間包含 1，判定 R-P3 無法區分。
- **R-P4（推送式更新）**：同上條件，推送（$\Delta=0.5$ 秒）後的增幅（相對 $T=0$）落在模擬器給的區間。只有在 R-P3 可區分時才檢驗。

## 6. Phase 2：模擬器檢查與審查（2026-11-24）

`analysis/test_routesim.py`（約 10 秒）：
- processor sharing：單一 replica 的平均延遲符合 M/D/1-PS 的 $w/(1-\rho)$（誤差 < 8%）。
- toy 例子（5060 型 ν = (4, 1)、4090 型 ν = (8, 6)，12 + 3 個 replica，兩類各半）的四個門檻依序是：$\Lambda_{\text{RR}}=24$、$\Lambda_{\text{P2C}}\approx30.5$、$\Lambda_{\text{pool}}\approx39.8$、$\Lambda_{\text{thr}}=48$。
  - RR、WRR、SB+JSW、SB+P2C、P2C 都在各自門檻的 0.9 倍穩定、1.1 倍不穩定，分別對應引理 3、R0、定理 R1、猜想 R1'、引理 R4。
  - 引理 R4 的上界在這個例子裡是緊的。
- 一個路由器時，快取裡有效的值永遠等於真實的請求數。
- 200 個隨機例子中，$\Lambda_{\text{P2C}}$ 上界都 $\le\Lambda_{\text{pool}}$。

獨立審查（另一個 agent）找到 4 個 WRONG，都已修正，細節在研究紀錄。

## 7. 模擬中看到的（描述性，還不是預測）

**Ray 預設的 P2C 在異質卡上撐不到 $\Lambda_{\text{pool}}$**：toy 例子裡門檻約 0.77 $\Lambda_{\text{pool}}$，正好是引理 R4 的上界。
- 原因是**只從 15 個裡隨機挑 2 個**：兩個都是 5060 的機率是 63%，這些請求只能給 5060。
- 不是因為它看請求數而不看工作量。審查用「看工作量、每次都探測」的 P2C 模擬，門檻一樣。
- 同一個例子裡，SB 撐到 $\Lambda_{\text{thr}}$ = 48，約是 P2C 的 1.57 倍。
- 這要用量到的 ν̂ 重算才算預測（R-P1 的對照組）。真實系統的 batch 行為不是 processor sharing，差距可能不同。

## 8. 跟前作的關係

- **llm-d `context-length-aware` / `accelerator-capability-aware`**：依 label 上手動填的 token 範圍分流。SB 的分流比例由 LP 從量到的容量算出，並有定理 R1、引理 R2 的保證。
- **Hurtado-Lange & Maguluri（2004.00538）**：異質 server 上 power-of-d 一般不是 throughput optimal。
  - 引理 R4 給出 power-of-d 在我們模型裡的具體上界，可以在跑之前算出。
  - SB 先依卡型分，再在同型內用 P2C，避開這個問題（R1'）。
- **Mitzenmacher（TPDS 2000）、LED（2002.08908）、DLB（2609.21079）**：過時資訊、多個 dispatcher 的理論。
  - 我們的部分是 Ray Serve 實際的快取機制（送出時更新、自己的完成會刷新時間戳、10 秒失效、有效值優先）在 KV 受限的異質 replica 上的效果與改法。
  - 理論結果直接引用，不重新證明。DLB 的理論部分還要讀，確認重疊多少。

## 9. Phase 3：模擬器的快取模型對真實的 Ray Serve（2026-11-24 事先登記，跑之前寫定）

**目的**：R-P3、R-P4 的數值要由 `analysis/routesim.py` 算出，而它對 Ray 快取的模型（第 1、4 節）是讀原始碼得到的。在拿它做預測之前，先用真實的 Ray Serve 2.60 路由器檢查這個模型（研究流程 Phase 3：重新實作的定義要跟參考實作一致）。

**設計**（`serving/stale_exp.py`）：
- 拓樸跟 Ray Serve LLM 的預設 app 相同：driver → Ingress（$R$ 個 replica，各有一個路由器）→ MockLLM（15 個 replica，Ray 預設的 P2C）。
- MockLLM 用 routesim 同一個 processor sharing（$\kappa=1$），完成時間用計時器準確排定。所以兩邊只差在路由器：一邊是 routesim 的模型，一邊是 Ray 本身。
- toy 例子同第 6 節；$\lambda=0.8\,\Lambda_{\text{P2C}}\approx24.4$；模型時間 1200 秒，前 200 秒不計（同 `test_routesim.py`）。
- 設定 $(R,T)\in\{(1,10),(8,0),(8,10)\}$。$T$ 用 Ingress 的環境變數 `RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S` 設定。
- **時間縮放 4 倍**：真實執行時 $\nu$、$\lambda$ 乘 4，$T$、時間長度除以 4，結果換回模型時間。模型裡這是準確的換算；只有 Ray 本身的延遲（約毫秒，相對於約 1 秒的 P99）沒有縮放。
- 真實執行的到達用 seed 7；模擬用 seed 100–104。
- **有效**的條件（不符合就重跑，不判定）：送出延遲的 p99 ≤ 0.1 秒（模型時間）、沒有失敗的請求、卡型正好 12 + 3 個、$R$ 個路由器都有收到請求。

**通過條件**（形式同 R-P3；模擬的區間在這段寫定後才算）：
- **V1**：每個設定的真實 P99 落在模擬 5 個 seed 的 [0.85 × 最小, 1.15 × 最大]。
- **V2**：真實的 P99$(R{=}8,T{=}10)$ / P99$(R{=}8,T{=}0)$ 落在模擬成對比值的 [0.85 × 最小, 1.15 × 最大]。
- **非平凡性**：V2 的區間下限要 > 1，「過時資訊沒有影響」的對照（比值 ≈ 1）才會失敗。另一個對照是「Ray 的快取比模型更常更新」，那會讓 $T=10$ 接近 $T=0$，同樣使 V2 失敗。
- **判讀**：
  - $(1,10)$ 的 V1 不通過：問題在 mock、driver 或 Ray 的額外延遲，不在快取模型；先查清楚再判讀其他設定。
  - V2 不通過：快取模型錯，回到 Phase 1 修第 1、4 節，修好前不用 routesim 算 R-P3、R-P4。

**已知的差異**（事先揭露）：
- 模擬把到達均勻隨機分給路由器；真實系統是 driver 的 P2C 分給 ingress replica，比隨機更平均。
- Ray 的探測是非同步 RPC（約毫秒），模擬是瞬間的。

**結果**（2026-11-24，`results/routing_mock/`，Ray 2.60.0，本機 M2）：

| 設定 | 真實 P99（模型秒） | 模擬區間 | V1 |
|---|---|---|---|
| $R=1,T=10$ | 4.62 | [3.28, 5.08] | 通過 |
| $R=8,T=0$ | 4.68 | [3.31, 5.17] | 通過 |
| $R=8,T=10$ | 8.57 | [6.61, 9.94] | 通過 |

- **V2**：比值 1.83，區間 [1.62, 2.36]，下限 > 1（非平凡）→ **通過**。
- 三次都有效：送出延遲 p99 ≤ 0.009 秒（模型時間）、沒有失敗、每個 Ingress 的路由器快取期限都等於設定值。
- **結論**：routesim 對 Ray 快取的模型在這個例子裡跟真實的 Ray Serve 一致，可以拿來算 R-P3、R-P4（仍要先用實測校正 $\kappa$）。
  多個路由器時的過時快取讓 P99 變成約 1.8 倍，這在真實的 Ray Serve 上也看得到，不只是模擬。

**第一次執行無效**（揭露）：
- 第一次用 Ingress 的 `runtime_env.env_vars` 設快取期限。$R=8,T=0$ 的 P99 = 8.74，V1 不通過，往下查才發現設定沒生效：
  - replica 裡的常數讀到了設定值，但路由器實際用的 `ReplicaQueueLengthCache` 是另一份模組副本，期限仍是 10 秒（用 gc 在 Ingress 裡檢查）。為什麼有兩份副本沒有查。
  - 2 個 replica 的小測試：設定沒生效時，$R=8,T=0$ 有 35% 的決定選到請求較多的 replica；在 `ray.init` 之前設環境變數後是 1%（$T=10$ 是 44%）。
- 修正：在 `ray.init` 之前設環境變數（raylet 與所有 worker 都會繼承），並把「路由器實際的快取期限等於設定值」加進有效條件。**通過條件與模擬區間都沒有改**，三個設定全部重跑。
- 無效的結果留在 `results/routing_mock/invalid_ttl_not_applied/`，不用來判定。
- **對叢集實驗的影響**：R-P3 要在 KubeRay 上改快取期限時，要設在 Ray pod 的容器環境變數裡（整個叢集），不能只設在 deployment 的 `runtime_env`；而且要像這裡一樣檢查實際的值。

## 10. 第一次 sweep 之後（2026-11-25）

資料：`results/profiling/20261124t130112z-sweep-rtx5060/`、`results/profiling/20261124t175624z-sweep-rtx4090/`（研究紀錄 2026-11-24、11-25）。

**還不能算**：第 5 節的前置（ν̂、κ）、`docs/model_v2_nu.md` 的 P2、R-P1 的分流比例都要負載裡每個類別的 ν̂ 已飽和（D1）。
- 未飽和：5060 是 in=128 的 3 類；4090 是 in ≤ 512 的 6 類與 (1024, 1024)。
- Azure conv trace 對應到格點後（D6），41% 的請求落在 4090 未飽和的類別、14% 落在 5060 未飽和的類別，不能拿掉。

**補量**（`estimate.py` 的 D17 在補量前寫定：後面的檔案有的類別整個取代前面的，不跨檔合併並發數）：

```bash
TARGET=vllm-smoke-4090 GPU=rtx4090 MODE=sweep \
  SWEEP_ARGS="--in-lens 128,512,1024 --out-lens 64,256,1024 --concurrency 128,256,512 --rounds 8" scripts/profile_incluster.sh
TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=sweep \
  SWEEP_ARGS="--in-lens 128 --out-lens 64,256,1024 --concurrency 128,256,512 --rounds 8" scripts/profile_incluster.sh
# 之後：estimate.py p2 / fractions 的 4090 參數寫成 <原本的 CSV>,<補量的 CSV>
```

- 並發數到 512：`max_num_seqs` = 256，超過的請求在 waiting 排隊，所以 X(512) 應該跟 X(256) 差不多（D1 判定飽和）。c=128 重量一次，讓判定用的兩個並發數來自同一次掃描。
- 時間（用已量到的 X 粗估）：4090 約 50 分鐘、5060 約 35 分鐘，另加每點的 drain。
- c=512 時負載 pod 自己可能跟不上：檢查 `_points.csv` 的 `running_max` 在 c ≥ 256 時有沒有到 256，以及負載 pod 的 CPU。

**引理 R5（速度比的範圍限制看類別的增益）**

兩種卡 $s,b$。若每個類別都有 $r_{\text{lo}}\le\nu_{b,c}/\nu_{s,c}\le r_{\text{hi}}$，則

$$\frac{\Lambda_{\text{thr}}}{\Lambda_{\text{pool}}}\le\frac{N_s+r_{\text{hi}}N_b}{N_s+r_{\text{lo}}N_b}\le\frac{r_{\text{hi}}}{r_{\text{lo}}}$$

*證明*：
1. 速度比全為常數 $r$ 時（$\nu_b=r\nu_s$），把 $b$ 的限制式除以 $r$ 再跟 $s$ 的相加，得 $\lambda\sum_cp_c/\nu_{s,c}\le N_s+rN_b$，所以 $\Lambda_{\text{thr}}\le(N_s+rN_b)/L_s=\Lambda_{\text{pool}}$；又 $\Lambda_{\text{pool}}\le\Lambda_{\text{thr}}$，兩者相等。
2. $\Lambda_{\text{thr}}$ 與 $\Lambda_{\text{pool}}=\sum_gN_g/L_g$ 都對 $\nu$ 單調。把 $\nu_b$ 換成 $r_{\text{hi}}\nu_s$ 只會讓 $\Lambda_{\text{thr}}$ 變大，換成 $r_{\text{lo}}\nu_s$ 只會讓 $\Lambda_{\text{pool}}$ 變小；兩者都套第 1 點。∎

- 路由器只看輸入長度時用合併後的容量；合併後的速度比是各輸出類別速度比的加權調和平均，仍在 $[r_{\text{lo}},r_{\text{hi}}]$ 裡，所以引理照樣成立。
- `test_upper_bound.py` 第 7 項：2000 個隨機例子沒有違反，上界可以達到（比值/上界最大 1.000）。

**描述性（不是預測）：兩邊都飽和的 8 個類別**
- 4090 對 5060 的速度比（`estimate.py nu` 的 ν̂ 相除）在 3.375–3.941 之間，$r_{\text{hi}}/r_{\text{lo}}=1.168$。
- 若補量後所有類別仍在這個範圍，由 R5，$\Lambda_{\text{thr}}/\Lambda_{\text{pool}}\le1.168<1.235$，**R-P1 跟 WRR 在跑之前就判定無法區分**（第 5 節的非平凡性）。
- 這 8 類的速度比沒有隨輸入長度變大（in=1024：3.94、3.49；in=3072：3.80、3.38、3.75）。不判定 P2：in ≤ 512 還沒有資料。
- 意思：在 Qwen2.5-1.5B、這兩種卡上，4090 對每一類都快約 3.4–3.9 倍，比較優勢小。跟 Ray 預設的 P2C 仍可能區分：P2C 的損失來自只從全部裡隨機挑 2 個（第 7 節），跟比較優勢無關。
- 對貢獻聲明的影響（要團隊決定）：若 R-P1 對 WRR 無法區分，路由器這部分的重點是「Ray 預設 P2C 在異質卡上的損失與補救」和過時狀態（第 4、9 節），不是門檻本身。

**κ（粗估，描述性）**：用 X(c=1)/ν̂（Little 定律：c=1 時 X = 1/平均延遲；第 5 節用中位數，正式值補量後再用程式算）。
- 5060 中位數 0.098（12 類，0.036–0.373），4090 中位數 0.084（8 類，0.043–0.243）。
- 跟 `test_routesim.py` 的 κ = 1/8 接近；那個情況下 T=10 對 T=0 的 P99 比值約 1.3，所以叢集上的 R-P3 效果可能比第 9 節 toy 例子的 1.83 小。

**叢集網路（`research/env_check.md` 2026-11-24）**：
- 跨節點連 pod IP 不通。5060 與 4090 在不同節點，所以 R-P1 到 R-P4 的叢集實驗（一個 deployment 的 replica 跨兩種卡）與 KubeRay 本身（head 與 worker 跨節點）都要等這個修好。原因未查明，要請管理者查（例如節點之間 flannel 的 VXLAN 封包有沒有被擋；這只是常見原因，沒有驗證）。
- node-29、node-10 的 kubelet `clusterDNS` 設錯：KubeRay 的 worker 預設用 head Service 的 DNS 名稱連 head（KubeRay v1.7.3 `pod.go`：worker 的 init container 等 GCS、`ray start --address` 都用 head 的 FQDN；沒在叢集上試），排到這兩台的 worker 會連不上。修好之前，Ray pod 要像負載 pod 一樣指定 kube-dns，或避開這兩台。

## 11. 多個路由器時的 token 負載（HackMD 12/06 2.2 / 2.4 的延伸，2026-12-07，還沒有實驗）

**問題**：HackMD 2.2 / 2.4 的 `inflight_tokens` 由路由器自己在送出、完成時加減，不用查 replica，所以「零額外延遲」。
但 Ray Serve 的每個 ingress replica（與每個 proxy）各有一個路由器。$R$ 個路由器平分流量時，每個只看得到自己送的那 $1/R$：

- 只看自己（local）：對 replica $j$ 的估計少了別人送的部分，期望誤差 $\frac{R-1}{R}L_j$（$L_j$ = 真正的 in-flight token）。
  如果每個路由器的分法相同，這是對所有 replica 同比例的低估，P2C 的比較不受影響；但閘門（2.4）用的是絕對值，
  $R$ 個路由器會一起放行，最多放進預算的 $R$ 倍——**閘門在多路由器下會失效**。
- 只看快照（replica 每 $T$ 秒回報一次，Ray 的 `record_routing_stats`，預設 $T=10$ s）：包含所有路由器，但過時（第 9 節的 κ 效應）。
- 合併（`serving/policy.py` 的 `observe`）：快照 + 快照之後自己的變動。誤差只剩「別的路由器在快照之後的淨變動」。
  在穩態、Poisson 近似下，平均年齡 $T/2$ 時誤差的標準差約 $\sqrt{2\lambda_j\frac{R-1}{R}\cdot\frac{T}{2}}$（$\lambda_j$ 用 token/s 計時要乘上每筆的 token 數）。
  （下面的 R-P5 說的「上式」就是這一條，跑之前寫的。）這只在 $T$ 遠小於停留時間時準：M/G/∞ 的精確式是
  $\mathrm{Var}(a)=2\lambda'\int_0^a P(S>u)\,du$（$\lambda'=\lambda_j\frac{R-1}{R}$，$a$ = 快照的年齡），$T$ 很大時誤差的變異數上限是 $2\lambda' E[S]$；
  每筆 token 數不同時要用 $E[X^2]$，不是平均 token 數的平方。（文件原本只寫近似式；模擬程式 `predicted_std` 用的是精確式，2026-12-07 審查指出兩者不一致後補上。）
- 只看自己的估計也會讓 2.1 的池負載（`pool_util`）低估，溢流的判斷一樣受影響；P2C 的比較只有在期望值上不受影響，變異數會變大。
- 沒有算進去的：路由器到 replica 的傳送時間與完成回呼的延遲（快照時間之前送出、還沒到 replica 的請求會被少算），以及節點之間的時鐘差。

**要檢查的預測（R-P5，跑之前寫定；用 `analysis/routesim.py` 加上 token 負載與三種估計，再用本機 Ray Serve 的 MockLLM 確認）**：
1. 閘門只用 local 估計、$R=4$ 時，實際的 in-flight token 會超過預算（最高可到約 $R$ 倍）；用合併估計時不會超過預算的 1.2 倍。
2. 合併估計的誤差的標準差落在上式的 ±30% 內（$T$ = 0.5、1、2 秒）。

### 11.1 結果（模擬，`analysis/multirouter_sim.py`，2026-12-07；用的就是 `serving/policy.py`）

設定：8 台同型 replica、服務時間指數分佈平均 2 秒（跟負載無關）、每筆 320 token、$R=4$、replica 每 $T$ 秒回報。

**R-P5.2（誤差）通過**：不開閘門、每台 2 req/s。合併估計的誤差標準差 275 / 385 / 543 token（$T$ = 0.5 / 1 / 2 秒），
上面的近似式是 277 / 392 / 554，比值 0.98–0.99（容許 ±30%）。只看自己的平均低估 969 token（$\frac{R-1}{R}\times$ 平均 4 筆 × 320 = 960）；
只看快照的標準差 337 / 498 / 749，比合併大。
精確式（M/G/∞：$\mathrm{Var}(a)=2\lambda'\int_0^a P(S>u)\,du$，模擬程式印的）是 266 / 362 / 475，實測偏大 3–14%（可能因為路由用 P2C、不是隨機分，到達不是 Poisson 拆分；未查）。

**R-P5.1（閘門）只對一半**：預算 = 4 筆，負載 0.8（R-P5.1 寫的時候沒有指定統計量與負載；下面兩個統計量、兩個負載下結論都一樣）：

| 估計 | 實際 in-flight 最多 | 超過 1.2 倍預算的時間 | 在路由器等（平均 / p99） |
|---|---|---|---|
| 只看自己 | 預算 × 2.5 | 73% | 0 / 0 s |
| 快照 + 自己的變動 | × 3.0 | 63% | 0.003 / 0.08 s |
| 預算分片（每個路由器 1/R，只看自己） | × 1.0 | 0% | 0.61 / 5.0 s |
| 全知（對照） | × 1.0 | 0% | 0.05 / 1.0 s |

- 「只看自己會超過預算」對（最高約 $R$ 倍）；「合併估計不會超過 1.2 倍」**錯**：快照顯示有空位時，每個路由器都在同一個快照上放行，
  在下一次回報前一起塞進去（羊群效應）。合併估計讓**選哪一台**準了，卻不能讓**放不放行**安全。
- 預算分片不用溝通就保證不超過，但每個路由器只能用自己那份，空間不能互借：平均等待是全知的 11 倍。
- **對 HackMD 2.4 的意義**：只有一個路由器時（`fleet.py`，或 Ray Serve 只有一個 ingress replica）閘門可以照做；
  多個路由器時要有協調：集中式的容量佇列（Ray 2.60 實驗中的 `CapacityQueueRouter` 就是這個設計）或租約式的預算。
- 限制：服務時間跟負載無關（沒有 continuous batching 的拖慢）、同型卡、回報立刻送達。
