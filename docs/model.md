# HeteroServe：系統模型、推導與預測（Phase 1）

> **以 HackMD 為準**：專題的問題與目標以 [vincentCH 的 HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe)（repo 內鏡像 `research/survey_vincentCH.md`）為正確定義。本文件以不看 SLO 的飽和吞吐量 ν 為主線，跟 HackMD（SLO 是硬限制、LP 係數是 SLO 下的容量）不符，待改（2026-11-25，見 `research/notes_1124_response.md`）。

**v2，2026-11-23**：依獨立審查修正。審查找到 4 個錯誤（W1–W4）與 12 個缺口，逐項處理見 [research_log.md](research_log.md)。

- 所有結果都只在第 1 節列出的假設下成立。
- 第 5、7.3 節的預測是在**還沒有任何量測資料時**寫定的，之後不改判準；若要改，要在研究紀錄裡寫明理由，並把該項改成描述性結果。

程式：[`analysis/upper_bound.py`](../analysis/upper_bound.py)；數值驗證：[`analysis/test_upper_bound.py`](../analysis/test_upper_bound.py)。

---

## 1. 模型與假設

| 符號 | 意義 | 單位 |
|---|---|---|
| $g \in \mathcal G$ | GPU 類型（`rtx5060`、`rtx4090`；第 7 節加上 4090 切片） | |
| $N_g$ | 類型 $g$ 的 replica 數（每個 replica 是一份完整模型） | 個 |
| $c \in \mathcal C$ | 請求類別 = （輸入長度區間, 輸出長度區間） | |
| $p_c$ | 類別 $c$ 佔總請求數的比例，$\sum_c p_c = 1$ | |
| $\lambda$ | 總到達率 | req/s |
| $\nu_{g,c}$ | 一個 $g$ replica 只處理 $c$ 時的**飽和 throughput** | req/s |
| $\mu_{g,c}$ | 一個 $g$ replica 只處理 $c$、Poisson 到達時，SLO 達成率 $\ge \alpha$ 的最大到達率（**SLO 容量**） | req/s |
| $L_g = \sum_c p_c/\nu_{g,c}$ | 類型 $g$ 的一個 replica 處理一個「平均請求」要花的時間 | s |
| $K_g$ | KV cache 容量 = `num_gpu_blocks` × `block_size` | tokens |

- $\nu_{g,c} = 0$ 表示不能服務，例如放不下。
- 有 $p_c > 0$ 的類別 $\nu_{g,c} = 0$ 時，$L_g = \infty$。

**假設**

- **A1a（時間分享的上限）**
  - 一個 $g$ replica 在長度 $T$ 的任何時段內，不論請求以什麼順序、什麼組合進來，各類別的完成數 $n_c$ 都滿足 $\sum_c n_c/\nu_{g,c} \le T\,(1+o(1))$。
  - **用在**：所有上界（引理 1、1b、4）。
- **A1b（時間分享可以達到）**
  - 任何到達率組合只要 $\sum_c \lambda_c/\nu_{g,c} < 1$，那個 replica 就穩定。
  - **用在**：「恰好」與「可以達到」的敘述（引理 1b、3 的另一個方向）。
- **A1a、A1b 可能不成立的理由**：continuous batching 會把 prefill 重（吃算力）和 decode 重（吃顯存頻寬）的請求放進同一個 batch。
  - 兩者互補時，混合後的 throughput 會**高於**時間分享，違反 A1a；
  - 長請求把 KV cache 佔滿、擠掉短請求時，會**低於**時間分享，違反 A1b。
  - P3 直接檢驗。
- **A1-SLO（啟發式）**
  - 若 Poisson 混合到達率 $\lambda_c$ 滿足 $\sum_c \lambda_c/\mu_{g,c} \le 1$，則每個類別的 SLO 達成率 $\ge\alpha$。
  - **這個假設連教科書的佇列都不成立**：FCFS M/D/1，兩個類別的服務時間 1.0 與 2.5，SLO 為停留時間 ≤ 3，$\alpha = 0.9$，在 $\sum\lambda_c/\mu_c = 1$ 時，長類別的達成率只有 0.657–0.835（審查的模擬，已重跑確認）。
  - 所以凡是建立在它上面的結果（引理 2、$\Lambda_{\text{static}}$）都只是參考值，要先過第 5 節的檢查 C1 才能用。
- **A2（同型相同、彼此獨立）**：同一型的卡效能相同；replica 之間不共用資源。切片違反這一點，見第 7 節。
- **A3（路由器知道類別）**：路由器可以依類別、用任意比例分流。
  - 實際上路由時**只知道輸入長度、不知道輸出長度**。所以「做得到的」分流要把同一個輸入區間、不同輸出區間的類別合併（見推論 1 與 `merge_classes`）。
  - 上界（引理 1）不受影響，因為少了資訊只會更差。
- **A5（類別標記）**：各請求的類別獨立同分佈，與到達時間獨立；各類別的長期到達率存在。

**模型裡沒有考慮的**：prefix cache、P/D 分離、路由決策的延遲、網路。

## 2. 定式

$$
\Lambda^*(\kappa) \;=\; \max_{\lambda,\;y}\ \lambda
$$

$$
\begin{aligned}
&\text{(1)}\quad \textstyle\sum_{g} y_{g,c} = \lambda\, p_c && \forall c \in \mathcal C \\
&\text{(2)}\quad \textstyle\sum_{c} y_{g,c} / \kappa_{g,c} \le N_g && \forall g \in \mathcal G \\
&\text{(3)}\quad y_{g,c} \ge 0,\quad y_{g,c} = 0 \text{ if } \kappa_{g,c} = 0
\end{aligned}
$$

- $y_{g,c}$（req/s）：類別 $c$ 分到類型 $g$ 的流量。分流比例為 $x_{g,c} = y_{g,c}/(\lambda p_c)$。
- (2) 是類型 $g$ 的時間預算。
- 取兩組容量來解：$\Lambda_{\text{thr}} = \Lambda^*(\nu)$；$\Lambda_{\text{static}} = \Lambda^*(\mu)$（只在 A1-SLO 下有意義）。
- 這是一個 LP，有 $|\mathcal G||\mathcal C|+1$ 個變數、$|\mathcal C|+|\mathcal G|$ 條限制式，用 HiGHS（`scipy.optimize.linprog`）解。

## 3. 結構結果

### 三個參考速率

$$
\Lambda_{\text{RR}} = \frac{N_{\text{tot}}}{\max_g L_g}
\;\;\le\;\;
\Lambda_{\text{pool}} = \sum_g \frac{N_g}{L_g}
\;\;\le\;\;
\Lambda_{\text{thr}} = \Lambda^*(\nu)
$$

| 速率 | 是誰的上界 | 從哪裡來 |
|---|---|---|
| $\Lambda_{\text{thr}}$ | 任何路由器 | 引理 1 |
| $\Lambda_{\text{pool}}$ | 任何**不看類別**的路由器，包括 P2C、JSQ、round-robin、隨機 | 引理 1b |
| $\Lambda_{\text{RR}}$ | **平均分配**的路由器，是它的穩定門檻 | 引理 3 |

兩段差距各有意義：
- $\Lambda_{\text{pool}}-\Lambda_{\text{RR}}$：依卡的速度**加權**或依佇列動態平衡的價值。
- $\Lambda_{\text{thr}}-\Lambda_{\text{pool}}$：**看類別**、利用比較優勢的價值。

**引理 1（任何穩定的路由器）**

在 A1a、A2、A5 下，任何路由器，只要每筆請求最終都會完成、而且系統穩定（長期完成率等於到達率 $\lambda$），就有 $\lambda \le \Lambda_{\text{thr}}$。

*證明*

1. 令 $n_{j,c}(T)$ 為 replica $j$ 在 $[0,T]$ 內完成的類別 $c$ 請求數。
2. 由 A1a，$n_{j,c}(T)/T$ 有界。取收斂子序列，令 $y_{g,c} = \lim\sum_{j\in g} n_{j,c}(T)/T$。
3. 由穩定性與 A5，$\sum_g y_{g,c} = \lambda p_c$，即 (1) 成立。
4. 對每個 replica 套用 A1a，同型加總後除以 $T$，得 $\sum_c y_{g,c}/\nu_{g,c}\le N_g$，即 (2) 成立。
5. 因此 $(\lambda,y)$ 是 LP 的可行解。∎

**關於 SLO（修正 W1）**：上面的上界，只適用於「每筆請求最終都會完成」的系統。如果路由器可以丟掉或無限期擱置請求：

- **以類別計算達成率**（每個類別都要 $\ge\alpha$）：在 SLO 內完成的部分本身必須滿足容量限制，所以 $\alpha\lambda \le \Lambda_{\text{thr}}$，也就是 $\lambda \le \Lambda_{\text{thr}}/\alpha$。
- **以全部請求計算達成率**：**沒有上界**。
  - 反例：一個 replica，類別 S 的 $\nu=10$、$\mu=8$、$p=0.9$；類別 L 的 $\nu=0.1$、$p=0.1$；$\alpha=0.9$。
  - 此時 $\Lambda_{\text{thr}}=0.917$。但只要從不服務 L，就能撐到 $\lambda = 8.89$，是 $\Lambda_{\text{thr}}$ 的 9.7 倍。
- **本專題的定義**：SLO 達成率**以類別計算**，而且路由器**不丟請求**。

**引理 1b（不看類別的路由器）**

在 A1a、A2、A5 下，任何路由決策不依賴「當前這筆請求的類別」的路由器，穩定時都有 $\lambda \le \Lambda_{\text{pool}}=\sum_g N_g/L_g$。這類路由器可以看佇列長度等即時狀態，例如 P2C、JSQ、round-robin。

在 A1b 下，這個速率是**做得到的**：以機率 $\propto N_g/L_g$ 把每筆請求送到類型 $g$，對任何 $\lambda<\Lambda_{\text{pool}}$ 都穩定。

*證明*

1. 由 A5，當前請求的類別與路由器的狀態、決策都獨立。所以長期而言，類別 $c$ 送到類型 $g$ 的比例 $x_{g,c}$ 與 $c$ 無關，記為 $x_g$，且 $\sum_g x_g=1$。
2. 由 (2)，$\lambda x_g L_g \le N_g$。
3. 對 $g$ 加總：$\lambda = \lambda\sum_g x_g \le \sum_g N_g/L_g$。
4. 可達成：令 $x_g = (N_g/L_g)/\Lambda_{\text{pool}}$，每型的負載為 $\lambda/\Lambda_{\text{pool}} < 1$，由 A1b 穩定。∎

**引理 3（平均分配）**

把每筆請求平均分給全部 $N_{\text{tot}}$ 個 replica 的路由器，穩定門檻是 $\Lambda_{\text{RR}} = N_{\text{tot}}/\max_g L_g$。這包括確定性的 round-robin 和均勻隨機，因為穩定與否只看長期比例。
- A1a 下：$\lambda \le \Lambda_{\text{RR}}$ 是必要條件。
- A1b 下：$\lambda<\Lambda_{\text{RR}}$ 是充分條件。

*證明*：每個 replica 的長期到達率為 $\lambda/N_{\text{tot}}$，類型 $g$ 的負載為 $(\lambda/N_{\text{tot}})L_g$。∎

**注意（修正 W2）**：引理 3 只講**穩定**，不講 SLO。把 $\kappa=\mu$ 代進去得到的值，**不是** round-robin 的 SLO 容量。
- 確定性 round-robin 會把 Poisson 流變成 Erlang 流，變異比較小，SLO 容量反而比均勻隨機高。
- 審查的模擬：2 個 M/D/1 replica，round-robin 能撐 $1.30\times\Lambda^*(\mu)$，均勻隨機 $0.996\times$（已重跑確認）。

**引理 2（A1-SLO 下的靜態分流）**

在 A1-SLO、A2、A5 下，且總到達為 Poisson、$\Lambda_{\text{static}}>0$ 時：令 $x^*$ 為 LP($\mu$) 的最佳解，對任何 $\lambda\le\Lambda_{\text{static}}$ 都成立：

> 每筆類別 $c$ 的請求，以機率 $x^*_{g,c}$ 送到類型 $g$，再**均勻隨機**送給該型的一個 replica（不能用 round-robin，否則每個 replica 收到的就不是 Poisson 流）。這樣每個類別的達成率都 $\ge\alpha$。

*證明*

1. Poisson 流隨機拆分後仍是獨立的 Poisson 流。
2. 每個 replica 的負載為 $\sum_c(\lambda p_c x^*_{g,c}/N_g)/\mu_{g,c}\le\lambda/\Lambda_{\text{static}}\le 1$。
3. 由 A1-SLO 得證。∎

**$\Lambda_{\text{static}}$ 的定位**：它只是一個**參考速率**，不是上界，也不是靜態路由器能達到的最好值（round-robin 就能超過它）。而且它依賴 A1-SLO，要先過檢查 C1 才能用。計畫書第 5 節的「理想上界」應改成 $\Lambda_{\text{thr}}$（任何路由器）與 $\Lambda_{\text{pool}}$（不看類別的路由器）。

### 兩種卡：比較優勢

**定理 1（門檻結構）**

設 $\mathcal G=\{A,B\}$，$r_c = \kappa_{A,c}/\kappa_{B,c}\in[0,\infty]$，其中 $\kappa_{A,c}=0$ 時 $r_c = 0$（只能給 $B$），$\kappa_{B,c}=0$ 時 $r_c = \infty$（只能給 $A$）。

把類別依 $r_c$ 由大到小排列（$r_c$ 相同時順序任意），則存在一組 LP 最佳解滿足：
- 前面一段類別全部給 $A$；
- 後面一段全部給 $B$；
- 至多一個類別被拆開。

*證明*

1. 固定 $\lambda=\Lambda^*$。$r=\infty$ 與 $r=0$ 的類別分配是強制的；扣掉它們用掉的時間，剩下 $A$ 的容量 $N'_A$ 與 $B$ 的容量 $N'_B$。
2. 其餘類別的可行性，等價於一個 fractional knapsack：在 $A$ 的容量 $\sum_c w_c x_c\le N'_A$ 下，最大化「從 $B$ 省下的時間」$\sum_c v_c x_c$。其中 $w_c=\lambda p_c/\kappa_{A,c}$、$v_c=\lambda p_c/\kappa_{B,c}$，$v_c/w_c=r_c$。
3. 依 $r_c$ 由大到小貪婪裝填就是最佳解，且至多一個物品只裝一部分（Dantzig 1957）。理由（交換論證）：
   - 若 $r_i>r_j$、$x_i<1$、$x_j>0$，把 $j$ 在 $A$ 上的時間 $\delta$ 換給 $i$，$A$ 的總時間不變，$B$ 多省下 $\delta(r_i-r_j)>0$。
4. 門檻解在 $\Lambda^*$ 下仍然可行，所以它也是 max-λ 問題的最佳解。∎

**推論 1（只看輸入長度的分流；修正 W3、W4）**

路由時不知道輸出長度。設輸入區間 $i$ 內各輸出區間的比例為 $q_{o|i}$。

- **合併**：在 A1a/A1b 下，對同一輸入區間用同一比例分流，等於一個類別，容量為
  $$\kappa_{g,i}=\Big(\sum_o q_{o|i}/\kappa_{g,(i,o)}\Big)^{-1}$$
  （`merge_classes`，測試 5 驗證過）。
- **門檻**：對合併後的類別套用定理 1。**若** $r_i=\kappa_{A,i}/\kappa_{B,i}$ 隨輸入長度不遞減，則「輸入長度 $\ge\tau$ 就送 $A$」（邊界上的一個區間依比例拆開）是只看輸入長度的分流中最佳的。
  - 這是充分條件，不是必要條件。
- **為什麼不能用原本的說法**：
  - 如果路由器知道輸出長度，最佳解是在所有 (輸入, 輸出) 類別的 $r$ 上切一個共同的門檻，也就是每個輸出區間各有一個輸入門檻 $\tau(o)$。單一個 $\tau$ 一般不是最佳：審查的反例損失 8.3%、10.1%。
  - $r$ 只是「接近」單調時，門檻規則也不一定是最佳：審查的反例在一處順序顛倒時損失 1.4%。

**計算量**：`solve_two_types` 為 $O(|\mathcal C|^2)$，只拿來驗證 LP。

**數值驗證**（`analysis/test_upper_bound.py`）：
- 2000 個兩卡型隨機例子，LP 與門檻解的最大相對差 $5.2\times10^{-14}$。
- 600 個 1–4 卡型例子，一半含 0 容量，檢查了：
  - LP 解可行且達到 $\lambda$；
  - 隨機分流都 $\le$ LP；
  - 引理 3 的公式；
  - $\Lambda_{\text{pool}}$ 等於「各類別同比例」的最佳值，且 $\Lambda_{\text{RR}}\le\Lambda_{\text{pool}}\le\Lambda_{\text{thr}}$；
  - 合併類別前後一致；
  - `solve_two_types` 會拒絕 0 容量。
- 變異測試：以下錯誤都會被測試抓到：
  - 排序反轉；
  - 部分卡型的預算加倍；
  - 0 容量當成有容量；
  - round-robin 用 min；
  - $\Lambda_{\text{pool}}$ 用 max；
  - 合併時用算術平均。

## 4. 由量測估計參數（先定好，之後不改）

- **$K_g$**：`_meta.json` 裡的 `num_gpu_blocks` × `block_size`。
- **$\hat\nu_{g,c}$**：closed-loop 掃描（`sweep.py`，`--rounds 8`）。
  - 對每個並發數 $C_k$，取時間窗 $[t_a,t_b]$：$t_a$ 是第一筆 steady 請求的送出時間，$t_b$ 是第一筆 drain 請求的送出時間。這段時間內所有 worker 都在忙。
  - $X_k$ = 完成時間（`start_ts + e2e_s`）落在這個時間窗內、而且成功的請求數，除以 $t_b-t_a$。
  - $\hat\nu=\max_k X_k$。若最大並發數的 $X$ 比前一格高超過 5%，代表還沒飽和，要把並發格點往上加到 vLLM 的 `max_num_seqs`。
- **$\hat\mu_{g,c}$**：open-loop Poisson（`loadgen.py`），每個速率跑 300 秒。
  - SLO 達成率 = TTFT $\le T_{\text{TTFT}}$ 且 TPOT $\le T_{\text{TPOT}}$ 的請求比例。
  - 在比例 1.1 的等比速率格點上，取達成率仍 $\ge\alpha$ 的最大速率。
  - 再取 $\hat\mu\leftarrow\min(\hat\mu,\hat\nu)$。
  - $T_{\text{TTFT}}$、$T_{\text{TPOT}}$、$\alpha$ 要在跑任何 $\mu$ 之前由團隊定好。
- **最大穩定到達率**（叢集或單卡，給 P4、P8 用）：
  - open-loop 以速率 $\lambda$ 跑 600 秒。積壓量 $B(t)$ = 已送出 − 已完成。
  - 若後半段 $B(t)$ 的最小平方斜率 $<0.01\lambda$，判定為穩定。
  - 在比例 1.1 的等比格點上，取最大的穩定速率。
  - **不能用超載時的完成率**：超載時 round-robin 的完成率會趨近 $\Lambda_{\text{pool}}$ 而不是 $\Lambda_{\text{RR}}$，因為慢的 replica 雖然積壓，仍以全速在做。
- **單一 replica 或單一切片的飽和完成率**（給 P3、P6 用）：
  - open-loop 以估計容量的 2 倍送 300 秒，取第 60–240 秒完成的請求數 / 180。
  - 同時記錄這段時間的實際完成類別比例 $\hat q$。
- **實作**：以上與第 5、7.3 節的判定都寫在 `analysis/estimate.py`。這裡沒寫明的細節（時間窗的邊界、失敗的請求怎麼算、「最大速率」怎麼取、P2 的長度怎麼對應到格點、open-loop 結果的有效條件等）定在該檔開頭的 D1–D13，2026-11-23 在任何量測資料出現前寫定，之後不改。

## 5. 預測與檢查（在看到資料前寫定）

### P1：KV 轉折點可以事先算出來

**預測**：每種卡、每個掃描點 (in, out, c)，且 $c\le$ `max_num_seqs`：
- 預測飽和：$S_{\text{pred}}=[\,c\lceil(\text{in}+\text{out})/\text{bs}\rceil>\text{num\_gpu\_blocks}\,]$。
- 觀測飽和：$S_{\text{obs}}=[\,\text{preemptions}>0\ \lor\ \text{running\_max}<c\,]$，數值取自 `_points.csv`。
  - 第二項涵蓋 KV 不夠時、請求直接在准入時排隊而沒有 preemption 的情況（審查 G10）。

**通過條件**：每種卡的準確率 $\ge90\%$，而且每個判錯的點都在預測邊界的相鄰一格並發數內。

**非平凡性**：拿不看長度的門檻 $[\,c\ge c_0\,]$ 當對照組，$c_0$ 在同一份資料上挑最好的值。若對照組也 $\ge90\%$，就判定 P1 無法區分。

### P2：比較優勢隨輸入長度遞增

**預測**：
- 用推論 1 的合併容量（$\kappa=\hat\nu$）。輸出比例 $q_{o|i}$ 取 Azure conv trace 在各輸入區間內的輸出分佈，輸出長度對應到最接近的掃描格點（64 / 256 / 1024）。
- $r_i = \hat\nu_{4090,i}/\hat\nu_{5060,i}$ 滿足：
  - 對所有相鄰的 $i$，$r_{i+1}\ge0.95\,r_i$（5% 容許量測雜訊）；而且
  - $r_{\text{最長}}/r_{\text{最短}}\ge1.2$。

**對照組**：「兩種卡等比例變慢」（$r$ 為常數），不會滿足第二個條件。

**後果**：
- 通過時，依推論 1 用輸入門檻分流。
- 不論通過與否，都報告 LP 最佳值與最佳門檻規則的差距（描述性結果）。

### P3：混合負載符合時間分享（A1a、A1b）

**作法**：
- 每種卡用 50/50 的 open-loop 混合負載量飽和完成率 $\hat\nu_{\text{mix}}$。兩個類別分別是 prefill 重的 (3072, 64) 和 decode 重的 (128, 1024)。
- 每筆請求**獨立抽**類別。不能「一半 worker 送一種」，那樣得到的會是算術平均（審查 G8）。

**預測**：$\hat\nu_{\text{mix}}/\nu_{\text{lin}}\in[0.85, 1.15]$，其中 $\nu_{\text{lin}}=1/\sum_c\hat q_c/\hat\nu_c$，用**實際完成的類別比例** $\hat q$ 計算。

**後果**：
- $>1.15$：互補，違反 A1a，引理 1、1b、4 不再是上界，要改用實測的混合容量。
- $<0.85$：違反 A1b，「可以達到」的敘述不成立。

**非平凡性**：
- continuous batching 讓 prefill 與 decode 互補是一個實際存在的機制，所以 $>1.15$ 是可能的結果。
- 若 $\hat\nu_1/\hat\nu_2\ge3.09$，這個區間也同時排除「算術平均」的行為（審查算出的區分門檻）。

### C1（使用 $\Lambda_{\text{static}}$ 前的檢查，不是預測）

- 每種卡用兩類混合，在 $\sum_c\lambda_c/\hat\mu_c=0.9$ 下跑 600 秒。
- 每個類別的達成率都 $\ge\alpha-0.05$ 才使用 $\Lambda_{\text{static}}$；否則只報告「A1-SLO 不成立」，結論裡不用它。

### P4：平均分配的穩定門檻

**預測**：叢集實驗中，round-robin 的最大穩定到達率（第 4 節的定義）落在 $\Lambda_{\text{RR}}(\hat\nu)$ 的 ±15% 內。

**對照組**：$\Lambda_{\text{pool}}(\hat\nu)$，即依速率加權的完美平衡。

**非平凡性**：$\Lambda_{\text{pool}}/\Lambda_{\text{RR}}\ge1.353$ 時，兩個 ±15% 區間才不重疊。跑之前先算出來，不到這個值就判定 P4 無法區分。

### P4b：P2C 接近它的上界

**預測**：Ray Serve 預設路由器（P2C）的最大穩定到達率落在 $[0.85,1.05]\times\Lambda_{\text{P2C}}(\hat\nu)$。
- $\Lambda_{\text{P2C}}=\min_B\text{pool}(B)/q_B\le\Lambda_{\text{pool}}$ 是 `docs/router.md` 引理 R4 的上界（`upper_bound.p2c_bound`）。

**理由**：
- 引理 R4 給出上界。
- P2C 依佇列長度選 replica，快的 replica 佇列消得快，會收到比較多請求，所以在兩個候選的限制內應接近上界。模擬的 toy 例子裡上界是緊的。

**可能失敗的理由**：佇列長度用請求數，不是工作量；Ray 的快取會讓資訊過時（`docs/router.md` 第 4 節）。

**更正（2026-11-24，資料出現前）**：原本的區間是 $[0.85,1.05]\times\Lambda_{\text{pool}}$。路由器的審查證明 P2C 受「只從 15 個裡挑 2 個」限制：4090 比 5060 快超過 3.49 倍時，上界已經 $<0.85\,\Lambda_{\text{pool}}$，原本的預測不可能通過，所以改成以 $\Lambda_{\text{P2C}}$ 為準。

## 6. 對計畫書的影響

1. **「理想上界」改成三個參考速率**（加權 round-robin 不看類別就能達到 $\Lambda_{\text{pool}}$，見 `docs/router.md` 引理 R0，路由器比較要包含它）：$\Lambda_{\text{RR}}\le\Lambda_{\text{pool}}\le\Lambda_{\text{thr}}$。路由器的比較，就是看各路由器落在哪裡。$\Lambda_{\text{static}}$ 只在通過 C1 後當作參考。
2. **「1 張 4090 約等於幾張 5060」依類別回答**：每個類別是 $r_c$；整個叢集的換算看 $\Lambda_{\text{pool}}$ 與 $\Lambda_{\text{thr}}$。
3. **只看輸入長度的分流要用合併後的類別**（推論 1）。
4. **工具已經有了**：開迴路負載產生器（`profiling/loadgen.py`）已經寫好。叢集層級的 round-robin 與最大穩定速率的量測，需要讓 `loadgen.py` 支援多個 endpoint，或用 Ray Serve 的路由器。
5. **SLO 門檻要先定**：$T_{\text{TTFT}}$、$T_{\text{TPOT}}$、$\alpha$ 要在量 $\mu$ 之前定好；達成率以類別計算，不丟請求。

## 7. HAMi 切片（GPU slicing）

### 7.1 設定

一張 4090 用 HAMi 切成 $K$ 份（`nvidia.com/gpumem-percentage` = $\lfloor100/K\rfloor$），每份跑一個 vLLM，也就是一個 Ray worker（`k8s/kuberay/raycluster.yaml` 的 `gpu-4090-slice`；profiling 用 `scripts/render_slices.sh`）。
- $K=3$ 時每份約 8106 MiB，跟 5060 的 8151 MiB 差不多，所以「4090 切 3 份」可以直接跟實體 5060 比較：同樣的顯存，但算力是共用的。

算力有兩種模式：

- **free**（`gpucores: 0`）：不限算力。$K$ 個行程的 kernel 由 driver 輪流執行，不同行程的 kernel 不會同時跑（HAMi-core 不用 MPS）。
- **capped**（`gpucores:` $\lfloor100/K\rfloor$）：HAMi-core 依 NVML 回報的使用率做回饋、用 token 節流（HAMi-core README："SM utilization is limited with a self-implemented time-sharing scheme"）。
  - 預設策略下，限制在 1–99 時生效：`src/multiprocess/multiprocess_memory_limit.c` 的 `utilization_switch` 預設為 1。
  - 這是讀 HAMi-core master（2026-11-21，`4314e0a`）得到的；叢集上 HAMi 2.9 附帶的版本可能不同。

不論哪種模式，HAMi 都**不切分 SM、也不隔離顯存頻寬**，只限制顯存**容量**。

### 7.2 理論

切片違反 A2：同一張卡上的 $K$ 個 replica 不獨立。所以另加一個假設：

- **A4（切片不會勝過整張卡）**：一張切成 $K$ 份的 4090，所有切片加總的各類別完成數 $n_c$ 在任何長度 $T$ 的時段內滿足 $\sum_c n_c/\nu^{\text{whole}}_c\le T(1+o(1))$。
  - **可能不成立的理由**：小模型的 vLLM 每一步都有不小的 CPU 開銷（排程、取樣）。一片在做 CPU 工作時，GPU 可以先跑別片的 kernel。P6 直接檢驗。

**引理 4（切片不會提高「知道卡型」與「不看類別」的上界）**

在 A1a（5060 與整張 4090）、A4、A5 下，不論哪些 4090 被切片：
- 任何穩定路由器都 $\le\Lambda_{\text{thr}}(\nu^{\text{whole}})$；
- 任何不看類別的穩定路由器都 $\le\Lambda_{\text{pool}}(\nu^{\text{whole}})$。

兩者都是沒切片的叢集的值。

*證明*：把每張切片卡的所有切片合起來，當成一個 4090 replica。A4 給出的限制與 A1a 對一個完整 replica 的限制相同，所以引理 1、1b 的論證不變。∎

**引理 5（平均分配在切片叢集上的穩定門檻）**

- 叢集 $12\times$5060 + $3K\times$切片：
  $$\Lambda^{(K)}_{\text{RR}}=(12+3K)/\max(L_{5060},L^{(K)}_{\text{slice}})$$
  其中 $L^{(K)}_{\text{slice}}$ 用 $\nu^{(K)}$ 算，即每一片在**另外 $K-1$ 片同時滿載**時的飽和 throughput。
  - 平均分配會讓所有切片同時有負載，所以 $\nu^{(K)}$ 對應的正是實際的工作點。
- 沒切片時：$\Lambda_{\text{RR}}=15/\max(L_{5060},L_{4090})$。

*證明*：直接套引理 3。∎

**含意**：
- 切片**不能**提高任何「會平衡負載」的路由器的上限（引理 4），包括 Ray Serve 預設的 P2C。它的代價是 KV 容量（P5）、throughput（P6）與隔離性（P7）。
- 但它可以幫助**平均分配**的路由器：把 4090 切成跟 5060 差不多大的切片，平均分配就不會被大卡和小卡的差異卡住。增益為
  $$G=\Lambda^{(3)}_{\text{RR}}/\Lambda_{\text{RR}}$$
  一般由實測 $\nu$ 算出。若 4090 比 5060 快（$L_{4090}\le L_{5060}$）、而且切片不比 5060 慢（$L^{(3)}_{\text{slice}}\le L_{5060}$），則 $G=21/15=1.4$。
- 所以「用 GPU 虛擬化取代讓路由器感知異質性」只在路由器**不平衡負載**時才有用。對 P2C 這類動態路由器，切片的價值要從延遲或隔離來看（P7、描述性結果），而不是容量。

### 7.3 預測（在看到資料前寫定）

**P5：切片浪費的 KV 可以事先算出來**

- **預測**：令 $W$ 為權重大小、$b$ 為每 token 的 KV bytes，$O$ 由整張卡的量測反推：$O = 0.85\,M - W - K_{\text{whole}}\cdot b$。則 $K$ 個切片的 KV 容量總和約為
  $$K_{\text{whole}} - (K-1)(W+O)/b$$
- **通過條件**：實測值在預測值的 ±10% 內。
- **對照組**：「依比例切分」，總和 $= K_{\text{whole}}$。兩者相差 $>20\%$ 時 P5 才有區分力。
  - 以 Qwen2.5-1.5B、$K=3$、$O\approx1$ GiB 估算，差約 290k token，約為 $K_{\text{whole}}$ 的 47%。
- **依賴**：HAMi 要讓 vLLM 看到的總顯存等於切片大小。若 vLLM 看到的是整張卡，P5 會明顯失敗，這本身也要記錄。

**P6：切片的 throughput 損失，decode 重的比 prefill 重的大**

- **量法**：$\nu^{(K)}_{\text{sum}}$ = $K$ 片同時滿載時，各片飽和完成率（第 4 節）的加總。每片各自一個 `loadgen.py`，同時開始。
- **預測**（free 模式，$K=3$）：
  - decode 重的 (128, 1024)：$\nu^{(3)}_{\text{sum}}/\nu^{\text{whole}}\le0.8$；
  - prefill 重的 (3072, 64)：比值至少比 decode 重的高 0.1。
- **理由**：
  - decode 每一步要把權重讀一遍。切片後每片的 batch 只有約 1/3，卻各讀一份權重，kernel 又不能同時跑。
  - 粗估比值 $\approx(W+Bb_{\text{ctx}})/(KW+Bb_{\text{ctx}})$，在上面的估算下約 0.56。
  - prefill 一次處理上千個 token，權重的讀取攤得開。
- **對照組**：「切片沒有代價」，比值 ≈ 1。
- **任何類別的比值 $>1.05$** 代表 A4 不成立，引理 4 也就不成立。

**P7：隔離性**

- **量法**：受害者切片跑 `sweep.py`，(128, 512)、c=1；其他 $K-1$ 片用 `loadgen.py` 滿載。比較受害者的 TPOT p50（有鄰居 / 沒鄰居）。
- **預測**：
  - free 模式：比值 $\ge1.5$；
  - capped 模式：比值 $\le1.2$，但「沒鄰居」時的 TPOT 比 free 模式高（被節流了）。
- **對照組**：「HAMi 切片彼此隔離」，兩種模式的比值都 ≈ 1。
- 實體 5060 在不同節點上，本來就互不影響，不需要量。

**P8：切片對平均分配與 P2C 的影響**

- **P8a**：round-robin 的最大穩定到達率比值（切片叢集 / 整張叢集）落在 $G$ 的 ±15% 內。
  - $G$ 由實測 $\nu$ 在跑之前算出。$1/1.353<G<1.353$ 時，與對照組「沒有影響」（比值 1）的 ±15% 區間會重疊，判定為無法區分。
  - （2026-11-23 更正，資料出現前：原本只寫 $G<1.353$，漏了 $G$ 很小的一側。切片比 5060 慢很多時 $G$ 可能小於 1。）
- **P8b**：P2C 的最大穩定到達率比值（切片 / 整張）$\le1.05$。
  - 這是引理 4 的直接推論。超過代表 A4 不成立，或 P2C 沒切片時離 $\Lambda_{\text{pool}}$ 很遠。

## 參考

- G. B. Dantzig, "Discrete-Variable Extremum Problems," *Operations Research* 5(2):266–288, 1957. doi:10.1287/opre.5.2.266（fractional knapsack 的貪婪解）。
- Demystifying Cost-Efficiency in LLM Serving over Heterogeneous GPUs, arXiv 2502.00722（ICML 2025）。
- HAMi v2.9.0：`docs/config.md`（資源名稱、`gpucores` 的預設行為）、`pkg/device/nvidia/device.go:465-469`（`use-gputype` 的比對方式）。
- HAMi-core（`4314e0a`）：README、`src/multiprocess/multiprocess_memory_limit.c`、`src/multiprocess/multiprocess_utilization_watcher.c`。
