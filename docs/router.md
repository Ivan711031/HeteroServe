# 異質感知路由器與過時狀態（Phase 1：模型、推導、預測）

2026-11-24 起草，同日依獨立審查修正（見 `docs/research_log.md`）。方向見 `research/directions.md` 的方向 1、2。記號沿用 `docs/model.md`。**沒有任何量測資料。**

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
- **工作量**：類別 $c$ 的請求在卡型 $g$ 上的工作量 $w_{g,c}=1/\nu_{g,c}$（replica·秒）。A1a、A1b、A5 照 `docs/model.md`。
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
- 這就是 `docs/model.md` 引理 1b 中「可以達到」那一半，這裡寫成一個具體的路由器。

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

4090 比 5060 快超過 3.49 倍（$L_{5060}/L_{4090}>3.49$）時，這個比值 $<0.85$，`docs/model.md` 的 P4b 原本的區間 $[0.85,1.05]\times\Lambda_{\text{pool}}$ 就不可能通過。P4b 已改成以 $\Lambda_{\text{P2C}}$ 為準（見該節的更正）。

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
- **R-P1（R1'）**：在叢集上，SB（同型用 P2C）的最大穩定到達率（`docs/model.md` 第 4 節的定義）落在 $[0.85,1.05]\times\Lambda_{\text{thr}}(\hat\nu)$。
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
