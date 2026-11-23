#!/usr/bin/env bash
# 下載 Azure LLM inference trace 2023（Splitwise, ISCA '24；CC-BY）到 data/，並檢查 sha256。
# sha256 是 2026-11-23 從官方 repo（Azure/AzurePublicDataset，master）下載時算的；不符就停下，不要直接改值。
# 檔案內容：TIMESTAMP, ContextTokens, GeneratedTokens，時間戳是 2023-11-16 約 1 小時。
#   conv：19366 筆、平均 5.53 req/s、輸入 p50/p90 = 1020/2734 token、in+out ≤ 4096 的佔 91.7%
#   code： 8819 筆、平均 2.57 req/s、到達很突發（間隔 CV 13）、in+out ≤ 4096 的佔 85.7%
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
base=https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data
while read -r sum name; do
  [ -f "data/$name" ] || curl -fsSL -o "data/$name" "$base/$name"
  echo "$sum  data/$name" | shasum -a 256 -c -
done <<'SUMS'
2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8 AzureLLMInferenceTrace_conv.csv
54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6 AzureLLMInferenceTrace_code.csv
SUMS
