# SLO 門檻提案（待團隊決定）

2026-11-24 提出。**請在任何人看 sweep 的延遲數字之前決定**，決定後記進 `docs/research_log.md` 與 `docs/model.md` 第 5.4 節，之後不改。

## 要決定什麼

`docs/model.md` 第 5 節的 SLO 容量 μ（每種卡、每個類別在 SLO 下能承受的最大 Poisson 到達率）需要三個數：

- $T_{\text{TTFT}}$：第一個 token 的延遲上限；
- $T_{\text{TPOT}}$：之後每個 token 的平均間隔上限，(最後一個 token − 第一個 token) / (輸出 token 數 − 1)，跟 NVIDIA AIPerf 的定義相同；
- $\alpha$：一個類別裡要有多少比例的請求**同時**滿足兩個門檻。失敗的請求算不滿足（`analysis/estimate.py` D3）。

這三個數只影響 μ̂ 與檢查 C1。P1–P8 用的是飽和 throughput ν，不受影響，所以冒煙測試與 sweep 可以先跑；但最好在看 sweep 的延遲數字前決定，免得事後挑門檻。

## 建議

**主要（確認性，用來算 μ̂ 與 C1）：「聊天」等級**

| 項目 | 值 | 依據 |
|---|---|---|
| $T_{\text{TPOT}}$ | **100 ms**（所有類別相同） | MLPerf Llama3.1-8B conversational 的 TPOT 上限；DynamoLLM 的 TBT。人的閱讀速度約 238 字/分 ≈ 190 ms/token，100 ms 留約 2 倍餘裕 |
| $T_{\text{TTFT}}(L)$ | **max(1 s, L / 1536 token/s)**，L = 輸入長度 | 1 s 是 Nielsen 的「不打斷思緒」上限；3072 token 時 = 2 s，等於 MLPerf Llama3.1-8B conversational 的 TTFT |
| $\alpha$ | **0.9**（每個類別分開算） | DistServe、SLOs-Serve、Vidur（TTFT）都用 90%。0.99 要很多樣本才準，見下方 |

$T_{\text{TTFT}}$ 隨輸入長度變長，原因是同一個門檻套在 128 與 3072 token 的請求上，不是對短的太鬆就是對長的太嚴。DynamoLLM（同樣用 Azure conversation trace）依輸入大小分三級 250 / 400 / 2000 ms；Andes 用「依 prefill 速度給預算、至少 1 s」。這裡用後者的形式，因為 trace 重播時輸入長度是連續的，公式比分級簡單。

各輸入長度的 $T_{\text{TTFT}}$：

| 輸入 L | 128 | 512 | 1024 | 1536 | 2048 | 3072 | 4096 |
|---|---|---|---|---|---|---|---|
| $T_{\text{TTFT}}$ | 1.0 s | 1.0 s | 1.0 s | 1.0 s | 1.33 s | 2.0 s | 2.67 s |

**附帶報告（描述性，不用來判定，用同一批資料算）**

- **互動等級**：$T_{\text{TPOT}}$ = 30 ms、$T_{\text{TTFT}}(L)$ = max(0.5 s, L / 6144 token/s)，即 3072 token 以內 0.5 s。對應 MLPerf Llama3.1-8B interactive（500 ms / 30 ms）。
- **$\alpha$ = 0.99**。

這兩個都比主要設定嚴，所以會在同一次速率掃描裡先不合格，不用另外跑實驗；若最低的速率就不合格，報告「低於最低速率」。

## 為什麼這樣選

1. **兩種卡用同一組門檻**。SLO 是給使用者的承諾，不能因為卡比較慢就放寬。若依各卡的空載延遲訂比例門檻（Splitwise、SLOs-Serve 的作法），慢的卡會拿到比較鬆的門檻，μ 反而好看。Splitwise 與 ThunderServe 用比例時，也是對同一張參考卡（A100）算。
2. **用絕對門檻**，可以直接跟 MLPerf 比。MLPerf 的 Server 情境同樣是 Poisson 到達、回報「能承受的最大 Poisson 速率」，跟我們的 μ 是同一種量。差別是 MLPerf 看的是 TTFT 的 P99 與 TPOT 的 P99 **分開**檢查，我們是每筆請求**同時**滿足（同 Scorpio），比較嚴，引用時要註明。
3. **8B 的門檻對 1.5B 是寬的一側**。同一級的卡上，1.5B 至少跟 8B 一樣快，所以空載時多半遠低於門檻；違反主要來自排隊，以及 prefill 與 decode 互相干擾。這正是我們要量的。
4. **若某種卡在空載時就超過門檻**（例如 5060 跑 (3072, 64)），那個 (卡, 類別) 的 μ 就是 0。這是合法的結果，`analysis/upper_bound.py` 的 LP 可以處理容量為 0 的情況，不需要因此改門檻。
5. **樣本數**：每個速率跑 300 秒，速率 λ 時約 300λ 筆。λ = 1 req/s 時 300 筆，達成率的標準誤約 $\sqrt{0.9\times0.1/300}\approx0.017$；α = 0.99 時同樣樣本只有約 3 筆會落在尾端，所以只當描述性結果。每個速率點的請求數會跟結果一起報告。

## 其他選項

| 選項 | $T_{\text{TTFT}}$ | $T_{\text{TPOT}}$ | $\alpha$ | 什麼時候選 |
|---|---|---|---|---|
| **A. 聊天（建議）** | max(1 s, L/1536) | 100 ms | 0.9 | 一般聊天服務，可跟 MLPerf 8B conversational 對照 |
| B. 互動 | max(0.5 s, L/6144) | 30 ms | 0.9 | 想強調低延遲；1.5B 在 5060 上可能大多數負載都達不到 |
| C. 閱讀速度 | max(2 s, L/1024) | 200 ms | 0.9 | 只求跟上閱讀速度（約 190 ms/token）；門檻鬆，μ 會接近 ν，SLO 的影響變小 |
| D. 照 MLPerf 原樣 | 2 s（不分長度） | 100 ms | P99，兩個門檻分開檢查 | 要跟 MLPerf 的數字直接比；但短輸入的 TTFT 幾乎不會違反 |

## 要團隊回覆的

1. 選 A / B / C / D，或提出其他值；
2. 同不同意 $T_{\text{TTFT}}$ 隨輸入長度變長（A、B、C 都是）；
3. 同不同意互動等級與 α = 0.99 只當描述性結果。

決定後：
- 記錄在研究紀錄與 `docs/model.md` 第 5.4 節；
- `analysis/estimate.py` 的達成率改成接受 $T_{\text{TTFT}}(L)$（目前是單一數值），並補測試。

## 來源（都已打開確認）

- MLPerf Inference：`mlcommons/inference` 的 `loadgen/mlperf.conf`（`llama3_1-8b.Server.ttft_latency = 2000`、`tpot_latency = 100`；interactive 500 / 30；`*.Server.target_latency_percentile = 99`）與 `mlcommons/inference_policies` 的 `inference_rules.adoc`。
- DistServe，arXiv 2401.09670（聊天：OPT-13B 0.25 s / 0.1 s，90% 達成率）。
- Splitwise，arXiv 2311.18677（以空載 DGX-A100 的倍數定義，P50 / P90 / P99）。
- Sarathi-Serve，arXiv 2403.02310（P99 TBT，空載的 5 倍與 25 倍）。
- DynamoLLM，arXiv 2408.00741（Azure conversation trace，依輸入大小 250 / 400 / 2000 ms，TBT 100 ms）。
- Mélange，arXiv 2404.14527（平均 TPOT 40 / 120 ms）。
- Scorpio，arXiv 2505.23022（每筆請求同時滿足 TTFT 與 TPOT）。
- SLOs-Serve，arXiv 2504.08784（TTFT 為空載的 3 / 5 倍，TPOT 50 / 100 ms，90%）。
- ThunderServe，arXiv 2502.09334（異質雲端 GPU，以 A100 延遲的倍數定義）。
- Vidur，arXiv 2405.05465（P90 TTFT 2 s、P99 TBT 200 ms）。
- Andes，arXiv 2404.16283（TTFT 依輸入長度給預算，至少 1 s）。
- J. Nielsen, *Usability Engineering*, 1993：0.1 s / 1 s / 10 s 的反應時間上限（nngroup.com/articles/response-times-3-important-limits/）。
- M. Brysbaert, "How many words do we read per minute?", *J. Memory and Language* 109:104047, 2019（默讀約 238 字/分）。換算成 token 用 OpenAI 的經驗值「1 token ≈ 3/4 個英文字」，Qwen2.5 的比例沒有實測。
