# 無效：快取期限沒有生效（2026-11-24 第一次執行）

這三次是用 Ingress deployment 的 `runtime_env.env_vars` 設 `RAY_SERVE_QUEUE_LENGTH_CACHE_TIMEOUT_S`。
replica 裡的常數讀到了設定值，但路由器實際用的 `ReplicaQueueLengthCache` 是另一份模組副本，期限仍是預設的 10 秒（用 gc 在 Ingress 裡檢查）。
所以 R8_T0、R8_T10 實際上都是 T = 10 秒（真實時間）= 40 秒（模型時間），不是設定的值。R1_T10 的 P99 不受影響（一個路由器時快取的有效值永遠準確），但設定一樣不對。

是在 R8_T0 的 V1 不通過、往下查時發現的。修正：在 `ray.init` 之前設環境變數，並把「每個 Ingress 的路由器快取期限等於設定值」加進有效條件。
只保留做紀錄，不用來判定。
