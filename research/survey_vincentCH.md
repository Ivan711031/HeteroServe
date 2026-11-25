<!-- 來源：https://hackmd.io/@vincentCH/rkkw56bpfe（2026-11-25 再擷取，內容未修改；新增 11/24 筆記與 FlexLLM。2026-11-22 的版本見 git 歷史）。survey 的評估見 survey_vincentCH_review.md，11/24 筆記的回應見 notes_1124_response.md -->

# 虛擬化專題


## 11/24 筆記
### 動機/目標
* 在「硬體規格高度不對稱（12 張 8GB 小卡 + 3 張 24GB 大卡）」下，直接套用現有的同質調度器會引發什麼具體災難？
* 考量到兩代顯卡在不同推論階段的結構性落差，這個專題真正要解決的核心痛點是什麼
    * 主要是關注 TTFT、TOPT、tail latency... 這些指標
* 希望透過什麼層面的機制設計？
    * 獲取 GPU 的各項即時參數，然後依照線性規劃 (測試出一套參數) 做分流
    * 單純做輸入的分流，還是還要有額外設計?


### 要做到什麼
* 考慮各種因素，分析這些因素具體會怎麼影響
* 把各類因素建模成一個線性規劃的數學模型

### 優化目標問題
* SLO 應該是個硬性的門檻值，不是要優化的目標，我們的目標應該是在達到 SLO 門檻值的情形下，去最大或最小化什麼? 
    * Cauchy、FlexLLM 是達到 SLO 門檻值下，最大化金錢成本的效益，但我們這裡沒有金錢成本問題
    * Demystifying 則不考慮 SLO，單純去最大化金錢成本的效益
    * SplitQuant 則是達到品質、精度的門檻下去最大化吞吐量
* 雖然我們沒有金錢成本的問題，但還是去假設一個值嗎? 還是有其他的最大/最小化目標? 

### 影響分配的關鍵因素
* 輸入長度（已知）
* 輸出長度（未知）
    * 要處理嗎，做初步預測? 
    * 還是不處理呢
* 排隊請求數
* 剩餘 KV Cache
* Token 級別負載
* 快取親和性（Prefix Cache）
* 還有...


### 線性規劃數學模型
* 具體要怎麼建呢? 
    * 以 Cauchy 為例，他是對於一個組合，去實測他如果要達到特定 SLO 門檻的話，可以生成多少 token/hour，因此把環境參數轉成數學模型
![image](https://hackmd.io/_uploads/HkYpnZm1Xx.png)
* 所以我們應該也是要用類似的方法去建嗎?
    * 所以要先決定我們要優化的目標是什麼?
    * 但我們考慮的參數太多的話有辦法這樣建嗎? 是否有其他參考論文?


### 針對現有資訊的問題
* 目前 AI 生成很多推導 (model.md)，但感覺沒有處理到問題，那些推導我不確定他們具體有什麼用，核心問題應該是上述提到的這些
* 關於 HAMi 切片的合理性：把 24GB 的 4090 切成三份 8GB 真的合理嗎
* 在小模型上推論的話，單次推論時間很短，所以延遲可能不只是模型本身，還有 Ray Serve 的分流機制，量測時要注意

---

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

#### FlexLLM
> FlexLLM: Flexible and Cost-Efficient LLM Serving with Heterogeneous GPUs
* Demystifying 的進一步版本，引入了 SLO-Aware 選擇優化器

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

