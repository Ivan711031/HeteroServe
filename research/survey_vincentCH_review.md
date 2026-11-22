# vincentCH survey 評估：對 HeteroServe 的用處

原文：[survey_vincentCH.md](survey_vincentCH.md)（來源 https://hackmd.io/@vincentCH/rkkw56bpfe）
評估日期：2026-11-22。論文資訊依摘要與搜尋結果確認，未讀全文。

## 總結

| 項目 | 用處 | 用在哪裡 |
|---|---|---|
| **Azure LLM inference trace** | ⭐⭐⭐ 最有用 | 階段二的負載產生器：補上「沒有真實流量」的缺口 |
| **Demystifying（ICML '25）** | ⭐⭐⭐ | 階段一的量測方法；它的 MILP 可當階段二的「理想上界」 |
| **LongWriter / cnn_dailymail** | ⭐⭐ | 極端負載：decode 重 / prefill 重 |
| **Cauchy（SoCC '25）** | ⭐⭐ | 指標定義可直接用；P/D 分離是否可行取決於節點間網路頻寬 |
| **ShareGPT** | ⭐⭐ | 對話型負載基準，跟其他論文可比 |
| **SplitQuant** | ⭐ | 離線、跨卡切模型，跟本專題設定差最多 |

這份 survey 最大的價值是**資料集**和 **Demystifying**。前者解決了我們沒有真實流量的問題，後者幾乎就是我們階段一、二要做的事。

---

## 逐項評估

### 1. Demystifying Cost-Efficiency in LLM Serving over Heterogeneous GPUs（ICML 2025，arXiv 2502.00722）

survey 的判斷「我們要做的事情大概就是復刻一遍這篇」**大致正確**，跟 proposal v2 的階段一、二吻合。但有兩個設定上的差異：

- **GPU 組合是固定的**：論文在解「要租哪些 GPU、各幾張」，我們的叢集已經是 12 × 5060 + 3 × 4090。所以它的 MILP 在我們這裡會退化成「**固定硬體下，各類請求該分給哪種卡**」的分配問題。這正好可以拿來當**階段二的理想上界**：用階段一量到的效能數據解這個最佳化，就知道現成路由器離最佳還差多少。
- **沒有租金**：硬體是自有的，「每美元的 token 數」沒有意義。可改用每張卡的 throughput，或用 exporter 的功耗數據算每焦耳的 token 數。

**可直接借用**：prefill-bound（長輸入短輸出）與 decode-bound（短輸入長輸出）的分類。5060 和 4090 在這兩類負載下的相對表現，很可能就是「依請求類型分流」最重要的依據。

### 2. Cauchy（SoCC 2025）

- 核心：prefill 和 decode 分到不同類型的 GPU，以「GPU Combo」為配置單位，作者報告每美元 token 數最多提升 38.3%。
- **指標定義可直接用**：Goodput、E2E latency、TTFT、TBT。proposal 的評估指標可以對齊它。
- **對我們的可行性有疑問**：P/D 分離要把 KV Cache 從 prefill 的卡傳到 decode 的卡。我們的每張 GPU 在**不同節點**上，只能走一般網路。粗估以 Qwen2.5-3B 為例，每個 token 的 KV 約 36 KB，2048 token 的 prompt 約 72 MB：
  - 1 GbE：約 0.6 秒，會吃掉大部分 TTFT 預算，不可行
  - 10 GbE：約 0.06 秒，可以考慮
- **建議**：列為階段三的候選，前提是先確認節點間的網路頻寬。這需要問管理者，或在階段一用 iperf 量。

### 3. SplitQuant（IEEE Cluster 2025；前身 LLM-PQ，arXiv 2403.01136）

- 離線服務、以 throughput 為目標，而且是把**一個模型切到多張卡**做 pipeline，在 T4、P100、V100、A100 上評估。
- 我們的設定是每張卡放一份完整模型、做線上服務，差異很大。
- **唯一可借用的想法**：不同卡用不同量化精度，例如 5060 跑 INT4、4090 跑 BF16。但這會讓兩邊的輸出品質不同，路由比較會變複雜，**不建議放進主線**。

### 4. 資料集

**Azure LLM inference trace（最重要）**
- 內容是真實服務的**到達時間戳**和每筆請求的**輸入 / 輸出 token 數**，不含文字內容。
  - 2023 版：code 與 conversation 兩種服務（Splitwise, ISCA '24 使用）
  - 2024 版：一週的資料（DynamoLLM 使用）。有鏡像紀錄顯示 2024 conversation 檔案曾被移除，使用前要到官方 repo 確認。
- **跟我們的工具剛好接得上**：`profiling/sweep.py` 已經用隨機 token id 精確控制輸入長度、用 `ignore_eos` 固定輸出長度，所以可以**照 trace 的時間與 token 數重播**，不需要原始文字。
- 這讓階段二的負載從「Poisson + 假設的長度分佈」變成「真實的到達波形 + 真實的長度分佈」，結論的可信度高很多。

**LongWriter-6k / cnn_dailymail**
- 分別是 decode 重與 prefill 重的極端負載，適合測「依請求類型分流」的效果。
- 因為我們只需要長度，也可以直接從這兩個資料集抽出 token 長度分佈來用。

**ShareGPT**
- survey 提到「版本有點太多，不確定是哪個」。vLLM 官方 benchmark 常用的是該 HF repo 裡的 `ShareGPT_V3_unfiltered_cleaned_split.json`，用這個版本，結果比較能跟其他論文對照（檔名請下載時再確認）。

---

## 建議的後續動作

1. **proposal 階段二的負載**改成以 Azure trace 重播為主，ShareGPT / LongWriter / cnn_dailymail 做敏感度分析。
2. **在負載產生器加 trace 重播模式**：讀 CSV（timestamp、ContextTokens、GeneratedTokens），依時間戳送出請求。
3. **階段二的理想上界**採用 Demystifying 式的最佳化（固定 GPU 組合下的請求分配）。
4. **階段一加量節點間網路頻寬**，決定 Cauchy 式 P/D 分離是否值得列入階段三。
5. **把 Demystifying 讀完全文**，特別是量測方法與 MILP 的定式，這是最值得精讀的一篇。

## 參考連結

- Demystifying: https://arxiv.org/abs/2502.00722
- Cauchy (SoCC '25): https://zhangmenghao.github.io/papers/SoCC2025-Cauchy.pdf
- SplitQuant: https://i.cs.hku.hk/~cwu/papers/jtzhao-cluster25.pdf ；LLM-PQ: https://arxiv.org/abs/2403.01136
- Azure Public Dataset: https://github.com/Azure/AzurePublicDataset
- LongWriter-6k: https://huggingface.co/datasets/zai-org/LongWriter-6k
- cnn_dailymail: https://huggingface.co/datasets/abisee/cnn_dailymail
- ShareGPT: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered
