#!/usr/bin/env bash
# 一個指令跑完叢集上的冒煙測試（README 第 1 步），回答三件事：
#   A. vLLM 0.29 能不能在 RTX 5060（sm_120）與 4090（driver 550）上跑
#   B. HAMi 把一張 4090 切 3 份（free 模式）時，每份容器內看到的顯存是不是約 8106 MiB
#      （順便得到 P5 要的 num_gpu_blocks：analysis/estimate.py p5）
#   C. NetworkPolicy 有沒有真的擋掉其他 namespace 的連線（要叢集的 CNI 支援 NetworkPolicy）
#
# 結果寫到 results/smoke/<UTC 時間>/：
#   run.log      指令、時間、git commit、全部輸出（IPv4 位址換成 <ip>、節點名稱換成 <node>）
#   <pod>.json   每個 pod 的 GPU 型號、driver、顯存、vLLM 版本、KV cache 設定、檢查結果
# 不記錄節點名稱、IP、GPU UUID；最後用 scripts/check_no_cluster_info.sh 再檢查一次。
#
# 會改動叢集：建立 namespace heteroserve 與 NetworkPolicy、依序建立 5 個 vLLM pod（同時最多佔 2 張卡），
# C 還會建立兩個暫時的 curl pod（heteroserve 與 PROBE_NS 各一個，跑完即刪）。
# 結束時（包括中途失敗或 Ctrl-C）刪掉所有測試 pod；KEEP=1 則保留。**執行前要先取得叢集管理者同意。**
#
# 用法（在正式機上、repo 根目錄）：
#   PROBE_NS=<可以建立暫時 pod 的另一個 namespace> scripts/smoke_all.sh
# 沒給 PROBE_NS 就跳過 C。IMAGE、MODEL、NODE_5060、NODE_4090 會傳給 render_*.sh。
# 全部約 20–40 分鐘，大部分時間在第一次拉映像（約 11 GB）與下載模型。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
NS=heteroserve
MEM_5060=8151 MEM_4090=24564               # 整張卡的 memory.total（MiB），research/env_check.md
MEM_SLICE=$((MEM_4090 * (100 / 3) / 100))  # HAMi gpumem-percentage 33% → 8106
PROBE_IMAGE=curlimages/curl:8.22.0
OUT="results/smoke/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
exec > >(LC_ALL=C sed -uE 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<ip>/g; s/worker-node-[0-9A-Za-z-]+/<node>/g' | tee "$OUT/run.log") 2>&1

echo "command: $0 $*"
echo "date_utc: $(date -u +%FT%TZ)"
echo "git: $(git rev-parse HEAD)$(git diff --quiet HEAD -- scripts k8s profiling || echo '（scripts / k8s / profiling 有未 commit 的修改）')"
echo "kubectl client: $(kubectl version --client 2>/dev/null | head -1)"
echo "IMAGE=${IMAGE:-預設} MODEL=${MODEL:-預設} PROBE_NS=${PROBE_NS:-（未設定，跳過 C）} KEEP=${KEEP:-0}"

summary=()
step() { echo; echo "######## $*"; }
wait_ready() {  # 等 pod Ready；pod 已失敗就提早結束
  local t=0 phase ready
  while (( t < 2400 )); do
    phase=$(kubectl -n $NS get pod "$1" -o jsonpath='{.status.phase}' 2>/dev/null)
    ready=$(kubectl -n $NS get pod "$1" -o jsonpath='{.status.containerStatuses[0].ready}' 2>/dev/null)
    if [[ "$phase" == Running && "$ready" == true ]]; then echo "  $1 Ready（${t}s）"; return 0; fi
    if [[ "$phase" == Failed || "$phase" == Succeeded ]]; then
      echo "  $1 已結束（${phase}），log 裡最早的錯誤（根本原因通常在這裡，不在最後的 traceback）："
      kubectl -n $NS logs "$1" 2>&1 | grep -nE "ERROR|Error|error:|CUDA|cuda" | head -20 | cut -c1-300 | sed 's/^/    /'
      echo "  log 最後 15 行："
      kubectl -n $NS logs "$1" 2>&1 | tail -15 | sed 's/^/    /'
      return 1
    fi
    sleep 10; t=$((t + 10))
  done
  echo "  $1 等了 ${t}s 還沒 Ready"; kubectl -n $NS describe pod "$1" | sed -n '/^Events:/,$p' | tail -15
  return 1
}
save_log() {  # 刪 pod 之前把完整的 vLLM log 存下來（IP、節點名稱、HF token 遮掉）
  kubectl -n $NS logs "$1" 2>&1 \
    | LC_ALL=C sed -E 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<ip>/g; s/worker-node-[0-9A-Za-z-]+/<node>/g; s/GPU-[0-9a-fA-F-]{36}/<gpu-uuid>/g; s/hf_[A-Za-z0-9]{30,}/<hf-token>/g' \
    > "$OUT/$1.log"
  echo "  完整 log：$OUT/$1.log（$(wc -l < "$OUT/$1.log") 行）"
}
check() {  # pod 預期顯存
  if EXPECT_MEM_MIB="$2" OUT_JSON="$OUT/$1.json" scripts/smoke_check.sh "$1"; then
    summary+=("PASS  $1"); else summary+=("FAIL  $1"); fi
  save_log "$1"
}
cleanup() {
  [[ "${KEEP:-0}" == 1 ]] && { echo "KEEP=1：保留 pod，用完記得 kubectl -n $NS delete pod -l stage=smoke"; return; }
  echo; echo "清除測試 pod"
  kubectl -n $NS delete pod -l stage=smoke --ignore-not-found --wait=false
  kubectl -n $NS delete pod -l app=heteroserve-np-probe --ignore-not-found --wait=false
  [[ -n "${PROBE_NS:-}" ]] && kubectl -n "$PROBE_NS" delete pod -l app=heteroserve-np-probe --ignore-not-found --wait=false
}
trap cleanup EXIT

step "0. namespace、NetworkPolicy、產生 YAML"
kubectl apply -f k8s/namespace.yaml -f k8s/networkpolicy.yaml || exit 1
scripts/render_smoke.sh >/dev/null && K=3 MODE=free scripts/render_slices.sh >/dev/null || exit 1

step "A. 整張卡：5060 與 4090"
kubectl apply -f k8s/smoke/rendered/vllm-smoke-5060.yaml -f k8s/smoke/rendered/vllm-smoke-4090.yaml || exit 1
wait_ready vllm-smoke-5060; check vllm-smoke-5060 $MEM_5060
wait_ready vllm-smoke-4090; check vllm-smoke-4090 $MEM_4090

step "C. NetworkPolicy"
probe() {  # 在 namespace $1 開一個暫時的 curl pod，依序連後面的 URL，印出各自的 HTTP 狀態碼（連不上 = 000）
  local ns=$1; shift
  # 固定放在 vLLM 那台節點：2026-11-24 實測跨節點連 pod IP 不通，不固定的話分不出是 NetworkPolicy 還是網路問題
  kubectl -n "$ns" run "np-probe-$RANDOM" --rm -i --quiet --restart=Never --pod-running-timeout=3m \
    --image=$PROBE_IMAGE --labels=app=heteroserve-np-probe \
    --overrides="{\"spec\":{\"nodeSelector\":{\"kubernetes.io/hostname\":\"$PROBE_NODE\"}}}" --command -- \
    sh -c 'for u in "$@"; do [ "$u" = APISERVER ] && u="https://$KUBERNETES_SERVICE_HOST:$KUBERNETES_SERVICE_PORT/healthz"
           curl -sk -o /dev/null -m 5 -w "%{http_code} " "$u"; done' sh "$@" 2>/dev/null \
    | grep -oE '[0-9]{3}' | tr '\n' ' '
}
if [[ -z "${PROBE_NS:-}" ]]; then
  echo "  未設定 PROBE_NS，跳過"; summary+=("SKIP  NetworkPolicy")
else
  ip=$(kubectl -n $NS get pod vllm-smoke-5060 -o jsonpath='{.status.podIP}')
  PROBE_NODE=$(kubectl -n $NS get pod vllm-smoke-5060 -o jsonpath='{.spec.nodeName}')
  api=APISERVER  # 對照：PROBE_NS 本身能不能往外連（probe 內換成 Service IP；任何狀態碼都算連得到）
  read -r same _ <<<"$(probe $NS "http://$ip:8000/health")"
  read -r other other_api <<<"$(probe "$PROBE_NS" "http://$ip:8000/health" "$api")"
  echo "  從 $NS 連 vLLM：${same:-無輸出}（預期 200）"
  echo "  從 $PROBE_NS 連 vLLM：${other:-無輸出}（預期 000 = 被擋）；連 API server：${other_api:-無輸出}（預期非 000）"
  if [[ "$same" != 200 ]]; then
    summary+=("??    NetworkPolicy：同 namespace 也連不到 vLLM，無法判斷（probe pod 拉不到映像？vLLM 沒起來？）")
  elif [[ "$other" == 200 ]]; then
    # 連得到 vLLM 本身就證明 probe 的網路正常，不需要 API server 的對照
    summary+=("FAIL  NetworkPolicy 沒有生效：$PROBE_NS 連得到 vLLM（CNI 可能不支援 NetworkPolicy，告訴管理者）")
  elif [[ -z "$other_api" || "$other_api" == 000 ]]; then
    summary+=("??    NetworkPolicy：$PROBE_NS 連不到 vLLM，但 probe 連 API server 也失敗，分不出是被擋還是網路問題")
  else
    summary+=("PASS  NetworkPolicy 擋住 $PROBE_NS")
  fi
fi

step "B. 4090 切 3 份（HAMi free 模式，每份 ${MEM_SLICE} MiB）"
kubectl -n $NS delete pod vllm-smoke-4090 --wait=true   # 切片要用同一張 4090，先讓出來
slices=(vllm-slice-k3-free-1 vllm-slice-k3-free-2 vllm-slice-k3-free-3)
for s in "${slices[@]}"; do kubectl apply -f "k8s/smoke/rendered/$s.yaml" || exit 1; done
for s in "${slices[@]}"; do wait_ready "$s"; check "$s" $MEM_SLICE; done

step "結果"
printf '  %s\n' "${summary[@]}"
echo "  P5（切片的 KV 容量）：python analysis/estimate.py p5 --whole $OUT/vllm-smoke-4090.json --slices $OUT/vllm-slice-k3-free-*.json"
if scripts/check_no_cluster_info.sh "$OUT"; then
  echo "  可以 commit：git add $OUT"
else
  echo "  ↑ 上面的檔案含叢集資訊，處理掉之前不要 commit"
fi
