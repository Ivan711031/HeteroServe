#!/usr/bin/env bash
# 驗證單卡 vLLM pod：(1) 啟動成功 (2) 容器內看到的 GPU 與顯存 (3) vLLM 版本與 API (4) metrics 齊全
# 用法：[EXPECT_MEM_MIB=8106] [EXPECT_VLLM=0.29.0] [OUT_JSON=results/smoke/X/pod.json] \
#         scripts/smoke_check.sh vllm-smoke-5060
#   EXPECT_MEM_MIB 容器內 nvidia-smi 的 memory.total 應有的值（±2%）。整張卡 = 卡的總量；
#                  HAMi 切片 = gpumem-percentage × 整張卡（4090 切 3 份 = 33% × 24564 ≈ 8106）
#   OUT_JSON       把 GPU 型號、driver、顯存、vLLM 版本、KV cache 設定、檢查結果寫成 JSON
#                  （給 analysis/estimate.py p5 用；不記錄節點名稱、IP、GPU UUID）
# 這個腳本只讀取狀態、送測試請求，不會修改叢集。
set -uo pipefail
POD="${1:?pod name}"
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
      --format=csv,noheader,nounits 2>&1 | grep -v '^\[HAMI' | head -1)   # HAMi-core 會在 stdout 插訊息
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
# 在 vLLM 容器裡用 python 連 localhost:8000，不經過 port-forward（GPU 節點沒有 socat，port-forward 不能用）
# 也不經過 pod 網路（2026-11-24 實測跨節點連 pod IP 不通）。
api() {  # api PATH [JSON body] → 印出回應內容；失敗時印空字串
  kubectl -n $NS exec "$POD" -- python3 -c '
import sys, urllib.request
url = "http://127.0.0.1:8000" + sys.argv[1]
data = sys.argv[2].encode() if len(sys.argv) > 2 else None
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
try:
    print(urllib.request.urlopen(req, timeout=60).read().decode())
except Exception as e:
    print("ERR", e, file=sys.stderr)
' "$@" 2>/dev/null
}
ver=$(api /version | python3 -c 'import sys,json;print(json.load(sys.stdin)["version"])' 2>/dev/null)
[[ -n "$ver" && "$ver" == "$EXPECT_VLLM"* ]] && ok "vLLM $ver" || bad "vLLM 版本「${ver}」，預期 $EXPECT_VLLM"
model=$(api /v1/models | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
[[ -n "$model" ]] && ok "model=$model" || bad "/v1/models 無回應"
resp=$(api /v1/completions "{\"model\":\"$model\",\"prompt\":\"Hello, my name is\",\"max_tokens\":16}")
grep -q '"text"' <<<"$resp" && ok "completion OK" || bad "completion 失敗：${resp:0:300}"

echo "== 4. Metrics"
m=$(api /metrics)
for k in vllm:num_requests_waiting vllm:num_requests_running vllm:kv_cache_usage_perc vllm:time_to_first_token_seconds \
         vllm:num_preemptions vllm:cache_config_info; do
  # 不要寫成 echo "$m" | grep -q：pipefail 下 grep -q 提早結束會讓 echo 收到 SIGPIPE，整條判成失敗
  grep -q "^$k" <<<"$m" && ok "$k" || bad "缺少 ${k}（版本不同可能改名，請用 grep vllm: 檢查）"
done
cc=$(grep '^vllm:cache_config_info{' <<<"$m" | head -1)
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
