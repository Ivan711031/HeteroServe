#!/usr/bin/env bash
# 下載 ShareGPT V3（HackMD 12/06 列的 anon8231489123/ShareGPT_Vicuna_unfiltered）到 data/sharegpt/，並檢查 sha256。
# sha256 = Hugging Face 上這個檔案的 LFS oid（2026-12-09 核對）；不符就停下，不要直接改值。
# 只有要重產 profiling/sharegpt_sessions.json 時才需要（analysis/sharegpt_sessions.py）；檔案 673 MB。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/sharegpt
f=data/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json
[ -f "$f" ] || curl -fsSL -o "$f" \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
echo "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4  $f" | shasum -a 256 -c -
