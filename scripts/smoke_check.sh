#!/usr/bin/env bash
# 驗證單卡 vLLM pod：(1) 啟動成功 (2) 看到整張卡的顯存 (3) 能回應 (4) metrics 齊全
# 用法：scripts/smoke_check.sh vllm-smoke-5060 [local_port]
# 這個腳本只讀取狀態、送測試請求，不會修改叢集。
set -uo pipefail
POD="${1:?pod name}"
PORT="${2:-18000}"
NS=heteroserve
pass=0; fail=0
ok()  { echo "  [PASS] $*"; pass=$((pass+1)); }
bad() { echo "  [FAIL] $*"; fail=$((fail+1)); }

echo "== 1. Pod 狀態"
phase=$(kubectl -n $NS get pod "$POD" -o jsonpath='{.status.phase}')
ready=$(kubectl -n $NS get pod "$POD" -o jsonpath='{.status.containerStatuses[0].ready}')
[[ "$phase" == Running && "$ready" == true ]] && ok "Running & Ready" || bad "phase=$phase ready=$ready（看 kubectl -n $NS logs $POD）"

echo "== 2. 容器內看到的 GPU / 顯存（HAMi 是否限制成 1/8）"
kubectl -n $NS exec "$POD" -- nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>&1 | sed 's/^/  /'
echo "  vLLM log 中的 KV cache 資訊："
kubectl -n $NS logs "$POD" 2>/dev/null | grep -iE "KV cache|GPU blocks|Available KV|sm_120|no kernel image|CUDA error" | tail -5 | sed 's/^/    /'

echo "== 3. API 回應"
kubectl -n $NS port-forward "pod/$POD" "$PORT:8000" >/dev/null 2>&1 &
PF=$!; trap 'kill $PF 2>/dev/null' EXIT; sleep 3
model=$(curl -s -m 10 "localhost:$PORT/v1/models" | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
[[ -n "$model" ]] && ok "model=$model" || bad "/v1/models 無回應"
resp=$(curl -s -m 60 "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"prompt\":\"Hello, my name is\",\"max_tokens\":16}")
echo "$resp" | grep -q '"text"' && ok "completion OK" || bad "completion 失敗：$resp"

echo "== 4. Metrics"
m=$(curl -s -m 10 "localhost:$PORT/metrics")
for k in vllm:num_requests_waiting vllm:num_requests_running vllm:kv_cache_usage_perc vllm:time_to_first_token_seconds; do
  echo "$m" | grep -q "^$k" && ok "$k" || bad "缺少 $k（版本不同可能改名，請用 grep vllm: 檢查）"
done

echo "== 結果：PASS=$pass FAIL=$fail"
[[ $fail -eq 0 ]]
