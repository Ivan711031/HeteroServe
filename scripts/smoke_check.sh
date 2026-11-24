#!/usr/bin/env bash
# 驗證單卡 vLLM pod：(1) 啟動成功 (2) 容器內看到的 GPU 與顯存 (3) vLLM 版本與 API (4) metrics 齊全
# 用法：[EXPECT_MEM_MIB=8106] [EXPECT_VLLM=0.29.0] [OUT_JSON=results/smoke/X/pod.json] \
#         scripts/smoke_check.sh vllm-smoke-5060 [local_port]
#   EXPECT_MEM_MIB 容器內 nvidia-smi 的 memory.total 應有的值（±2%）。整張卡 = 卡的總量；
#                  HAMi 切片 = gpumem-percentage × 整張卡（4090 切 3 份 = 33% × 24564 ≈ 8106）
#   OUT_JSON       把 GPU 型號、driver、顯存、vLLM 版本、KV cache 設定、檢查結果寫成 JSON
#                  （給 analysis/estimate.py p5 用；不記錄節點名稱、IP、GPU UUID）
# 這個腳本只讀取狀態、送測試請求，不會修改叢集。
set -uo pipefail
POD="${1:?pod name}"
PORT="${2:-18000}"
EXPECT_VLLM="${EXPECT_VLLM:-0.29.0}"
NS=heteroserve
pass=0; fail=0
ok()  { echo "  [PASS] $*"; pass=$((pass+1)); }
bad() { echo "  [FAIL] $*"; fail=$((fail+1)); }

echo "== 1. Pod 狀態（${POD}）"
phase=$(kubectl -n $NS get pod "$POD" -o jsonpath='{.status.phase}')
ready=$(kubectl -n $NS get pod "$POD" -o jsonpath='{.status.containerStatuses[0].ready}')
[[ "$phase" == Running && "$ready" == true ]] && ok "Running & Ready" || bad "phase=$phase ready=${ready}（看 kubectl -n $NS logs ${POD}）"

echo "== 2. 容器內看到的 GPU / 顯存（HAMi 的限制有沒有生效）"
gpu=$(kubectl -n $NS exec "$POD" -- nvidia-smi --query-gpu=name,driver_version,memory.total \
      --format=csv,noheader,nounits 2>&1 | head -1)
IFS=, read -r gpu_name driver mem_total <<<"$gpu"
gpu_name=$(echo "$gpu_name" | xargs); driver=$(echo "${driver:-}" | xargs); mem_total=$(echo "${mem_total:-}" | xargs)
echo "  name=$gpu_name driver=$driver memory.total=${mem_total} MiB"
if [[ -n "${EXPECT_MEM_MIB:-}" ]]; then
  awk -v a="$mem_total" -v e="$EXPECT_MEM_MIB" 'BEGIN { exit !(a + 0 > 0 && a >= 0.98 * e && a <= 1.02 * e) }' \
    && ok "顯存 ${mem_total} MiB ≈ 預期 ${EXPECT_MEM_MIB} MiB" \
    || bad "顯存 ${mem_total} MiB，預期 ${EXPECT_MEM_MIB} MiB（±2%）"
fi
echo "  vLLM log 中的 KV cache 資訊："
kubectl -n $NS logs "$POD" 2>/dev/null | grep -iE "KV cache|GPU blocks|Available KV|Maximum concurrency|total_gpu_memory|Memory profiling|sm_120|no kernel image|CUDA error|out of memory" \
  | tail -8 | sed 's/^/    /'

echo "== 3. vLLM 版本與 API"
PF_LOG=$(mktemp)
kubectl -n $NS port-forward "pod/$POD" "$PORT:8000" >"$PF_LOG" 2>&1 &
PF=$!; trap 'kill $PF 2>/dev/null; rm -f "$PF_LOG"' EXIT
# 等 port-forward 真的接通（最多 30 秒），不要固定只等 3 秒
for _ in $(seq 1 30); do
  curl -s -m 2 -o /dev/null "localhost:$PORT/health" && break
  kill -0 $PF 2>/dev/null || break
  sleep 1
done
if ! curl -s -m 5 -o /dev/null "localhost:$PORT/health"; then
  echo "  port-forward 沒有接通，kubectl port-forward 的輸出："
  sed 's/^/    /' "$PF_LOG"
fi
ver=$(curl -s -m 10 "localhost:$PORT/version" | python3 -c 'import sys,json;print(json.load(sys.stdin)["version"])' 2>/dev/null)
[[ -n "$ver" && "$ver" == "$EXPECT_VLLM"* ]] && ok "vLLM $ver" || bad "vLLM 版本「${ver}」，預期 $EXPECT_VLLM"
model=$(curl -s -m 10 "localhost:$PORT/v1/models" | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
[[ -n "$model" ]] && ok "model=$model" || bad "/v1/models 無回應"
resp=$(curl -s -m 60 "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"prompt\":\"Hello, my name is\",\"max_tokens\":16}")
echo "$resp" | grep -q '"text"' && ok "completion OK" || bad "completion 失敗：$resp"

echo "== 4. Metrics"
m=$(curl -s -m 10 "localhost:$PORT/metrics")
for k in vllm:num_requests_waiting vllm:num_requests_running vllm:kv_cache_usage_perc vllm:time_to_first_token_seconds \
         vllm:num_preemptions vllm:cache_config_info; do
  echo "$m" | grep -q "^$k" && ok "$k" || bad "缺少 ${k}（版本不同可能改名，請用 grep vllm: 檢查）"
done
cc=$(echo "$m" | grep '^vllm:cache_config_info{' | head -1)
echo "  ${cc:0:300}"

echo "== 結果（${POD}）：PASS=$pass FAIL=$fail"
if [[ -n "${OUT_JSON:-}" ]]; then
  mkdir -p "$(dirname "$OUT_JSON")"
  POD="$POD" GPU_NAME="$gpu_name" DRIVER="$driver" MEM="$mem_total" EXPECT="${EXPECT_MEM_MIB:-}" VER="$ver" \
  MODEL="$model" CC="$cc" PASS="$pass" FAIL="$fail" python3 - "$OUT_JSON" <<'EOF'
import json, os, re, sys
from datetime import datetime, timezone
e = os.environ
cc = dict(re.findall(r'(\w+)="([^"]*)"', e["CC"]))
num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None  # noqa: E731
rec = dict(pod=e["POD"], date_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           gpu_name=e["GPU_NAME"], driver=e["DRIVER"], mem_total_mib=num(e["MEM"]),
           mem_expected_mib=num(e["EXPECT"]), vllm_version=e["VER"], model=e["MODEL"],
           cache_config_info={k: cc[k] for k in ("num_gpu_blocks", "block_size", "gpu_memory_utilization",
                                                   "cache_dtype", "enable_prefix_caching") if k in cc},
           checks_pass=int(e["PASS"]), checks_fail=int(e["FAIL"]))
open(sys.argv[1], "w").write(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
EOF
  echo "  寫入 $OUT_JSON"
fi
[[ $fail -eq 0 ]]
