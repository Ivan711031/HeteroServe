<!-- 來源：https://hackmd.io/@vincentCH/rkkw56bpfe（2026-11-22 擷取，內容未修改）。評估見 survey_vincentCH_review.md -->

# 虛擬化專題

## LLM serving survey

### 論文參考
#### Demystifying
> Demystifying Cost-Efficiency in LLM Serving over Heterogeneous GPUs (ICML 2025)

* 核心貢獻是用量化數據證明異質 GPU 的互補優勢，並用 MILP 演算法實現自動化的最佳硬體租用與請求分派
* 對不同 GPU 進行了大量量化測試，除了 Throughput、Latencies 等，還結合了租金的成本因素
* 也探討了計算瓶頸型（Prefill-bound / 長輸入短輸出） 與 記憶體頻寬瓶頸型（Decode-bound / 短輸入長輸出）請求的性質差異
* 提出一個 MILP 演算法，簡單來說就是解一個純數學的最佳化問題，然後實際應用到工程上

:::info
這個問題的基本版，其實我們要做的事情大概就是復刻一遍這篇? 
:::

#### Cauchy
> Cauchy: A Cost-Efficient LLM Serving System through Adaptive Heterogeneous Deployment

* 首個結合階段解耦與異質 GPU 匹配的作法，白話來說，就是 Prefill 階段（首字生成）在一種 GPU 上做，然後把資料搬到另一個 GPU，Decode 階段（逐字生成）在另一個 GPU 上做
* 其餘都是實務工程上的設計
* 這篇有 Goodput、E2E Request Latency、Time-to-First-Token、Time-Between-Tokens 等指標可以參考使用方式 (前一篇沒有)

:::info
感覺可以是建立在前一篇之上的進階延伸
:::


#### SplitQuant
> SplitQuant: Resource-Efficient LLM Offline Serving on Heterogeneous GPUs via Phase-Aware Model Partition and Adaptive Quantization
* 首創將以下三大關鍵維度納入同一個數學模型進行聯合優化（Co-optimization）
    * 「自適應混合精度量化（Adaptive Mixed-Precision Quantization）」
    * 「階段感知模型切分（Phase-Aware Model Partitioning）」
    * 「微批次大小（Micro-Batch Sizing）
* 把上述參數化成一個整數線性規劃(ILP)問題來解
* 但這篇是離線服務，不是線上服務。以極大化系統吞吞量為目標，而不是 SLO 相關

:::info
如果我們要做多一點，應該也是類似用這種方向，將多個維度的因素同時考慮進來做優化
:::


### datasets
#### [Azure](https://github.com/Azure/AzurePublicDataset)
* 包含豐富的長短輸入/輸出分佈，還帶有真實的時間動態到達波形
* 用於測試在流量波動或動態請求的首選
* 用於 Cauchy、Demystifying

#### [cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail)
* 長輸入、短輸出
* 用於 SplitQuant

#### [LongWriter](https://huggingface.co/datasets/zai-org/LongWriter-6k)
* 短輸入、長輸出
* 用於 Cauchy

#### [shareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/main)
* 經典的 Balanced Input-Output 對話
* 版本有點太多我不確定具體是哪個，可能先不用
* 用於 Cauchy、Demystifying、SplitQuant

