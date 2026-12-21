#!/usr/bin/env bash
# 推上 repo 前檢查檔案裡有沒有叢集資訊：IPv4 位址（127.x、0.0.0.0 除外）、節點與正式機名稱、
# kubeconfig 憑證、token、GPU UUID。只印出檔名與行號，不印出內容。
# 用法：scripts/check_no_cluster_info.sh [路徑 ...]（預設 results/）。找到時回傳 1。
set -uo pipefail
[[ $# -gt 0 ]] || set -- "$(dirname "$0")/../results"
hits=$(
  {
    grep -rnoIE '([0-9]{1,3}\.){3}[0-9]{1,3}' "$@" | grep -vE ':(127\.[0-9.]+|0\.0\.0\.0)$'
    grep -rnoIiE 'worker-node|ctai|vastai|mainserver' "$@"
    grep -rnoIE 'certificate-authority-data|client-(key|certificate)-data|-----BEGIN [A-Z ]+-----' "$@"
    grep -rnoIE 'eyJhbGciOi|GPU-[0-9a-fA-F]{8}-|hf_[A-Za-z0-9]{30,}' "$@"
    # grep -I 跳過二進位檔，壓縮過的逐筆 CSV（*.csv.gz 的 error 欄會有連線位址）要解開來查
    find "$@" -type f -name '*.gz' 2>/dev/null | while IFS= read -r z; do
      gzip -dc -- "$z" | grep -noiE '([0-9]{1,3}\.){3}[0-9]{1,3}|worker-node|ctai|vastai|mainserver|eyJhbGciOi|GPU-[0-9a-fA-F]{8}-|hf_[A-Za-z0-9]{30,}' \
        | grep -vE ':(127\.[0-9.]+|0\.0\.0\.0)$' | sed "s|^|$z:|"
      if (( PIPESTATUS[0] != 0 )); then printf '%s:unreadable gzip\n' "$z"; fi
    done
  } 2>/dev/null | cut -d: -f1,2 | sort -u
)
if [[ -n "$hits" ]]; then
  echo "找到可能的叢集資訊（檔案:行號）："
  echo "$hits" | sed 's/^/  /'
  exit 1
fi
echo "沒有找到叢集資訊：$*"
