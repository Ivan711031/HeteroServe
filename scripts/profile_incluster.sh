#!/usr/bin/env bash
# 在叢集內跑 profiling：起一個負載 pod（k8s/profiling/loadgen-pod.yaml.tmpl），讓它直接連被測的 vLLM pod，
# 跑完把結果複製回 results/profiling/<RUN_ID>/，再刪掉負載 pod。
# 不經過 port-forward，所以 TTFT 不含 control plane 的跨網路延遲，也不會加重平台共用的 API server 負擔。
#
# 前提：被測的 vLLM pod 已經在 heteroserve namespace 裡 Ready，例如
#   NODE_5060=worker-node-29-rtx5060 scripts/render_smoke.sh
#   kubectl apply -f k8s/smoke/rendered/vllm-smoke-5060.yaml
#
# 用法（在正式機上、repo 根目錄）：
#   closed-loop 掃描（sweep.py）：
#     TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=sweep scripts/profile_incluster.sh
#     （SWEEP_ARGS 預設是 README 第 2 步的參數，可以覆寫）
#   open-loop 負載（loadgen.py），trace 會放進 ConfigMap、掛在 /data：
#     TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=loadgen TRACE=data/AzureLLMInferenceTrace_conv.csv \
#       LOADGEN_ARGS="--trace /data/AzureLLMInferenceTrace_conv.csv --speed 0.5 --duration 600" \
#       scripts/profile_incluster.sh
#   SLO 容量 C（profiling/capacity.py，HackMD 12/06 第 1.1 節；trace 一樣放進 ConfigMap）：
#     TARGET=vllm-smoke-5060 GPU=rtx5060 MODE=capacity TRACE=data/AzureLLMInferenceTrace_conv.csv \
#       CAPACITY_ARGS="--start 256=4,768=2,1536=1,3072=0.5" scripts/profile_incluster.sh
#     （預設 --slo strict=0.5,0.05 --slo relaxed=1.5,0.1 --duration 300；負載 pod 另外裝 numpy、scipy）
#
# 其他環境變數：
#   LOADGEN_NODE  放負載 pod 的節點（預設 = 被測 pod 所在的節點）。2026-11-24 實測：同節點 pod 互連正常，
#                 跨節點連 pod IP 不通（000），所以預設放同一台；負載 pod 只用 2–4 CPU，節點有 20 CPU
#   TIMEOUT       最多等幾秒（預設 21600 = 6 小時）
#   KEEP=1        結束後保留負載 pod 與 Service（除錯用）
#   DRY_RUN=1     只產生 YAML 到 k8s/profiling/rendered/，不連叢集（可在本機用 validate_manifests.py 檢查）
#
# 會改動叢集：在 heteroserve namespace 建立 / 更新 ConfigMap（程式碼、trace）、Service、負載 pod，
# 並替被測 pod 加上 label heteroserve-target。負載 pod 不要求 GPU（2–4 CPU、2–4 GiB）。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
NS=heteroserve

: "${TARGET:?要設定 TARGET（被測 vLLM pod 名稱，例如 vllm-smoke-5060）}"
: "${GPU:?要設定 GPU（標記用，例如 rtx5060 / rtx4090）}"
MODE="${MODE:-sweep}"
LOADGEN_NODE="${LOADGEN_NODE:-}"   # 空 = 之後設成被測 pod 的節點
TIMEOUT="${TIMEOUT:-21600}"
SWEEP_ARGS="${SWEEP_ARGS:---in-lens 128,512,1024,2048,3072 --out-lens 64,256,1024 --concurrency 1,4,16,64,128 --rounds 8}"
TRACE="${TRACE:-}"

RUN_ID="$(date -u +%Y%m%dt%H%M%Sz)-$MODE-$GPU"
NAME="loadgen-$RUN_ID"
URL="http://$TARGET:8000"   # Service 名稱 = TARGET；結果檔裡只會出現這個 DNS 名稱，不會有 pod IP
case "$MODE" in
  sweep)   EXPERIMENT="python sweep.py --url $URL --gpu $GPU $SWEEP_ARGS --out /results/$RUN_ID/profile_$GPU.csv" ;;
  loadgen) : "${LOADGEN_ARGS:?MODE=loadgen 要設定 LOADGEN_ARGS，例如 --trace /data/X.csv --speed 0.5 --duration 600}"
           EXPERIMENT="python loadgen.py --url $URL --gpu $GPU $LOADGEN_ARGS --out /results/$RUN_ID/loadgen_$GPU.csv" ;;
  capacity) : "${TRACE:?MODE=capacity 要設定 TRACE（例如 data/AzureLLMInferenceTrace_conv.csv）}"
           EXPERIMENT="pip install --no-cache-dir -q --disable-pip-version-check numpy==2.5.5 scipy==1.18.1 && python capacity.py --url $URL --gpu $GPU --trace /data/$(basename "$TRACE") --slo strict=0.5,0.05 --slo relaxed=1.5,0.1 --duration 300 ${CAPACITY_ARGS:-} --out /results/$RUN_ID" ;;
  *) echo "MODE 要是 sweep、loadgen 或 capacity" >&2; exit 1 ;;
esac

TRACE_CM=heteroserve-trace-none
if [[ -n "$TRACE" ]]; then
  [[ -f "$TRACE" ]] || { echo "找不到 ${TRACE}（先跑 scripts/fetch_azure_trace.sh）" >&2; exit 1; }
  size=$(wc -c < "$TRACE")
  (( size < 1000000 )) || { echo "$TRACE 有 $size bytes，超過 ConfigMap 上限（約 1 MiB）" >&2; exit 1; }
  TRACE_CM="heteroserve-trace-$(basename "$TRACE" .csv | tr 'A-Z_' 'a-z-')"
fi

# ---- 產生 YAML ----
if [[ -z "$LOADGEN_NODE" ]]; then
  if [[ "${DRY_RUN:-0}" == 1 ]]; then LOADGEN_NODE="<target-node>"
  else LOADGEN_NODE=$(kubectl -n $NS get pod "$TARGET" -o jsonpath='{.spec.nodeName}' 2>/dev/null)
       [[ -n "$LOADGEN_NODE" ]] || { echo "找不到被測 pod ${TARGET}（先部署它）" >&2; exit 1; }
  fi
fi
out=k8s/profiling/rendered
mkdir -p "$out"
EXPERIMENT_JSON=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$EXPERIMENT")
TARGET_URL="$URL"
# 有些節點的 kubelet clusterDNS 不是 kube-dns（2026-11-24 查到 node-29、node-10），負載 pod 直接指定 kube-dns
if [[ "${DRY_RUN:-0}" == 1 ]]; then CLUSTER_DNS="${CLUSTER_DNS:-10.96.0.10}"
else CLUSTER_DNS=$(kubectl -n kube-system get svc kube-dns -o jsonpath='{.spec.clusterIP}')
     [[ -n "$CLUSTER_DNS" ]] || { echo "查不到 kube-dns 的 ClusterIP" >&2; exit 1; }
fi
export NAME RUN_ID TRACE_CM EXPERIMENT_JSON TARGET TARGET_URL CLUSTER_DNS
NODE="$LOADGEN_NODE" envsubst '${NAME} ${NODE} ${RUN_ID} ${EXPERIMENT_JSON} ${TRACE_CM} ${TARGET_URL} ${CLUSTER_DNS}' \
  < k8s/profiling/loadgen-pod.yaml.tmpl > "$out/$NAME.yaml"
envsubst '${TARGET}' < k8s/profiling/target-svc.yaml.tmpl > "$out/svc-$TARGET.yaml"
echo "wrote $out/$NAME.yaml、$out/svc-$TARGET.yaml"
echo "experiment: $EXPERIMENT"
[[ "${DRY_RUN:-0}" == 1 ]] && { echo "DRY_RUN=1：不連叢集"; exit 0; }

# ---- 以下會改動叢集 ----
OUT_LOCAL="results/profiling/$RUN_ID"
mkdir -p "$OUT_LOCAL"
exec > >(LC_ALL=C sed -uE 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<ip>/g; s/worker-node-[0-9A-Za-z-]+/<node>/g' | tee "$OUT_LOCAL/run.log") 2>&1
echo "command: $0"
echo "date_utc: $(date -u +%FT%TZ)"
echo "git: $(git rev-parse HEAD)$(git diff --quiet HEAD -- scripts k8s profiling || echo '（scripts / k8s / profiling 有未 commit 的修改）')"
echo "TARGET=$TARGET GPU=$GPU MODE=$MODE TRACE=${TRACE:-無}"
echo "experiment: $EXPERIMENT"

phase=$(kubectl -n $NS get pod "$TARGET" -o jsonpath='{.status.phase}' 2>/dev/null)
ready=$(kubectl -n $NS get pod "$TARGET" -o jsonpath='{.status.containerStatuses[0].ready}' 2>/dev/null)
[[ "$phase" == Running && "$ready" == true ]] || { echo "被測 pod $TARGET 沒有 Ready（phase=${phase:-不存在}）"; exit 1; }
target_node=$(kubectl -n $NS get pod "$TARGET" -o jsonpath='{.spec.nodeName}')
if [[ "$target_node" != "$LOADGEN_NODE" ]]; then
  echo "注意：負載 pod（${LOADGEN_NODE}）跟被測 pod 不在同一台。2026-11-24 實測跨節點連 pod IP 不通，可能會全部逾時"
fi

rc=1
copied=0
copy_results() {
  [[ $copied == 1 ]] && return
  copied=1
  echo "== 複製結果到 $OUT_LOCAL"
  kubectl -n $NS cp "$NAME:/results/$RUN_ID" "$OUT_LOCAL" 2>&1 | grep -v "Removing leading" || true
  kubectl -n $NS logs "$NAME" > "$OUT_LOCAL/pod.log" 2>&1 || true
}
cleanup() {
  kubectl -n $NS get pod "$NAME" >/dev/null 2>&1 && copy_results
  if [[ "${KEEP:-0}" == 1 ]]; then
    echo "KEEP=1：保留 pod $NAME 與 Service ${TARGET}（用完記得刪）"
  else
    kubectl -n $NS delete pod "$NAME" --ignore-not-found --wait=false
    kubectl -n $NS delete svc "$TARGET" --ignore-not-found --wait=false
  fi
  if scripts/check_no_cluster_info.sh "$OUT_LOCAL" >/dev/null; then
    echo "結果在 ${OUT_LOCAL}（沒有叢集資訊）"
  else
    echo "結果在 ${OUT_LOCAL}，但含叢集資訊（scripts/check_no_cluster_info.sh ${OUT_LOCAL}），處理掉之前不要 commit"
  fi
  echo "exit code: $rc"
}
trap cleanup EXIT

echo "== ConfigMap / Service / label"
kubectl -n $NS create configmap heteroserve-code \
  --from-file=profiling/sweep.py --from-file=profiling/loadgen.py --from-file=profiling/capacity.py \
  --from-file=analysis/estimate.py --from-file=analysis/kv_capacity.py --from-file=analysis/upper_bound.py \
  --dry-run=client -o yaml | kubectl apply -f - || exit 1
if [[ -n "$TRACE" ]]; then
  # server-side apply: client-side apply copies the whole trace (~0.7 MB) into an annotation, whose limit is 256 KiB
  kubectl -n $NS create configmap "$TRACE_CM" --from-file="$TRACE" --dry-run=client -o yaml \
    | kubectl apply --server-side --force-conflicts --field-manager=heteroserve -f - || exit 1
fi
kubectl -n $NS label pod "$TARGET" "heteroserve-target=$TARGET" --overwrite || exit 1
kubectl apply -f "$out/svc-$TARGET.yaml" || exit 1

echo "== 部署負載 pod $NAME"
kubectl apply -f "$out/$NAME.yaml" || exit 1

t=0; last_log=0
while (( t < TIMEOUT )); do
  if code=$(kubectl -n $NS exec "$NAME" -- cat /results/EXIT 2>/dev/null); then
    rc=$code; echo "== 實驗結束（${t}s），結束碼 $rc"; break
  fi
  p=$(kubectl -n $NS get pod "$NAME" -o jsonpath='{.status.phase}' 2>/dev/null)
  if [[ "$p" == Failed || "$p" == Succeeded ]]; then
    echo "== 負載 pod 已結束（${p}），log 最後 30 行："; kubectl -n $NS logs "$NAME" 2>&1 | tail -30 | sed 's/^/    /'
    break
  fi
  if (( t - last_log >= 300 )); then  # 每 5 分鐘印一次進度
    echo "-- ${t}s（pod ${p}）"; kubectl -n $NS logs "$NAME" --tail=3 2>/dev/null | sed 's/^/    /'
    last_log=$t
  fi
  sleep 15; t=$((t + 15))
done
(( t < TIMEOUT )) || echo "== 等了 ${TIMEOUT}s 還沒結束，先複製目前的結果"
copy_results
exit "$rc"
