#!/usr/bin/env bash
# 多卡分流比較（baseline 對 LP 分流）：在幾台 GPU 節點上各起一個 vLLM（hostNetwork），
# 在另一台節點起負載 pod（profiling/fleet.py 兼路由器），對每個速率、每個策略各跑一次 Poisson 負載。
# 為什麼用 hostNetwork 與實體 IP：見 k8s/fleet/loadgen-host.yaml.tmpl。
#
# 用法（在正式機上、repo 根目錄）：
#   NODES_5060=<節點>,<節點> NODES_4090=<節點> LOADGEN_NODE=<節點> \
#     PLAN=results/fleet/plan_2x5060_1x4090.json scripts/fleet_compare.sh
# 其他環境變數：
#   RATES      逗號分隔（預設 12,18,24,30,36,42 req/s）
#   POLICIES   逗號分隔（預設 rr,weighted,lp,p2c）；每個速率內的順序依速率輪換，避免固定先後
#   DURATION   每次送請求的秒數（預設 180）；GRACE 之後還沒完成的取消（預設 60）
#   PAUSE      每次之間的間隔秒數（預設 15，讓上一次的請求清空）
#   KEEP_VLLM=1  結束後保留 vLLM pod
#
# 會改動叢集：在 heteroserve namespace 建立 vLLM pod（每台一張整卡、hostNetwork、port 18000）、
# 一個 ConfigMap 與負載 pod（只用 CPU），結束後刪除。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
NS=heteroserve
PORT=18000
: "${NODES_5060:?}" "${NODES_4090:?}" "${LOADGEN_NODE:?}" "${PLAN:?}"
RATES="${RATES:-12,18,24,30,36,42}"
POLICIES="${POLICIES:-rr,weighted,lp,p2c}"
DURATION="${DURATION:-180}"
GRACE="${GRACE:-60}"
PAUSE="${PAUSE:-15}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.29.0-x86_64-cu129}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
[[ -f "$PLAN" ]] || { echo "找不到 $PLAN（先跑 analysis/fleet_plan.py）" >&2; exit 1; }

RUN_ID="$(date -u +%Y%m%dt%H%M%Sz)-fleet"
OUT_LOCAL="results/fleet/$RUN_ID"
out=k8s/fleet/rendered
mkdir -p "$out" "$OUT_LOCAL"
exec > >(LC_ALL=C sed -uE 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<ip>/g; s/worker-node-[0-9A-Za-z-]+/<node>/g' | tee "$OUT_LOCAL/run.log") 2>&1
echo "date_utc: $(date -u +%FT%TZ)"
echo "git: $(git rev-parse HEAD)$(git diff --quiet HEAD -- scripts k8s profiling analysis || echo '（有未 commit 的修改）')"
echo "RATES=$RATES POLICIES=$POLICIES DURATION=$DURATION GRACE=$GRACE PLAN=$PLAN"
cp "$PLAN" "$OUT_LOCAL/plan.json"

pods=()
LG="fleet-loadgen-$RUN_ID"
cleanup() {
  kubectl -n $NS delete pod "$LG" --ignore-not-found --wait=false
  if [[ "${KEEP_VLLM:-0}" != 1 ]]; then
    for p in "${pods[@]}"; do kubectl -n $NS delete pod "$p" --ignore-not-found --wait=false; done
  fi
}
trap cleanup EXIT

# ---- vLLM pods：從冒煙測試的模板改成 hostNetwork、port 18000 ----
backends=()
k=0
for spec in $(echo "$NODES_5060" | tr , '\n' | sed 's/^/rtx5060=/') $(echo "$NODES_4090" | tr , '\n' | sed 's/^/rtx4090=/'); do
  gpu=${spec%%=*}; node=${spec#*=}
  name="fleet-vllm-$k-$gpu"
  NAME=$name NODE=$node IMAGE=$IMAGE MODEL=$MODEL GPU_MEM_UTIL=0.85 MAX_LEN=4096 GPUMEM_PCT=100 GPUCORES=100 \
    envsubst '${NAME} ${NODE} ${IMAGE} ${MODEL} ${GPU_MEM_UTIL} ${MAX_LEN} ${GPUMEM_PCT} ${GPUCORES}' \
    < k8s/smoke/vllm-smoke.yaml.tmpl \
    | sed -e 's/stage: smoke/stage: fleet/' -e 's/^  restartPolicy: Never/  restartPolicy: Never\n  hostNetwork: true/' \
          -e "s/--port=8000/--port=$PORT/" -e "s/containerPort: 8000/containerPort: $PORT/" \
          -e "s/path: \/health, port: 8000/path: \/health, port: $PORT/" > "$out/$name.yaml"
  grep -q "hostNetwork: true" "$out/$name.yaml" && grep -q "port: $PORT}" "$out/$name.yaml" || { echo "模板改寫失敗：$name"; exit 1; }
  kubectl apply -f "$out/$name.yaml" || exit 1
  pods+=("$name")
  ip=$(kubectl get node "$node" -o jsonpath='{.metadata.annotations.flannel\.alpha\.coreos\.com/public-ip}')
  [[ -n "$ip" ]] || { echo "查不到 $node 的實體 IP"; exit 1; }
  backends+=("--backend $gpu=http://$ip:$PORT")
  k=$((k + 1))
done
for p in "${pods[@]}"; do
  kubectl -n $NS wait --for=condition=Ready "pod/$p" --timeout=1500s || { echo "$p 沒有 Ready"; kubectl -n $NS logs "$p" --tail=30; exit 1; }
done
echo "== vLLM 都 Ready：${pods[*]}"

# ---- 實驗指令：每個速率內，策略的順序依速率輪換 ----
IFS=, read -ra R <<< "$RATES"
IFS=, read -ra P <<< "$POLICIES"
cmd=""
for ri in "${!R[@]}"; do
  for pj in "${!P[@]}"; do
    pol=${P[$(( (pj + ri) % ${#P[@]} ))]}
    r=${R[$ri]}
    cmd+="python fleet.py ${backends[*]} --plan plan.json --policy $pol --rate $r --duration $DURATION --grace $GRACE --seed $ri --out /results/$RUN_ID/r${r}_${pol}.csv || exit \$?; sleep $PAUSE; "
  done
done
EXPERIMENT_JSON=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$cmd")
kubectl -n $NS create configmap heteroserve-fleet-code --from-file=profiling/sweep.py --from-file=profiling/fleet.py \
  --from-file=plan.json="$PLAN" --dry-run=client -o yaml | kubectl apply -f - || exit 1
NAME=$LG NODE=$LOADGEN_NODE RUN_ID=$RUN_ID EXPERIMENT_JSON=$EXPERIMENT_JSON \
  envsubst '${NAME} ${NODE} ${RUN_ID} ${EXPERIMENT_JSON}' < k8s/fleet/loadgen-host.yaml.tmpl > "$out/$LG.yaml"
kubectl apply -f "$out/$LG.yaml" || exit 1
echo "== 負載 pod $LG，共 $(( ${#R[@]} * ${#P[@]} )) 次，每次約 $((DURATION + PAUSE)) 秒以上"

rc=1; t=0; last=0
while :; do
  if code=$(kubectl -n $NS exec "$LG" -- cat /results/EXIT 2>/dev/null); then rc=$code; echo "== 結束（${t}s）rc=$rc"; break; fi
  ph=$(kubectl -n $NS get pod "$LG" -o jsonpath='{.status.phase}' 2>/dev/null)
  [[ "$ph" == Failed || "$ph" == Succeeded ]] && { echo "== 負載 pod $ph"; break; }
  if (( t - last >= 300 )); then echo "-- ${t}s"; kubectl -n $NS logs "$LG" --tail=2 2>/dev/null | sed 's/^/    /'; last=$t; fi
  sleep 15; t=$((t + 15))
done
kubectl -n $NS cp "$LG:/results/$RUN_ID" "$OUT_LOCAL" 2>&1 | grep -v "Removing leading" || true
kubectl -n $NS logs "$LG" > "$OUT_LOCAL/pod.log" 2>&1 || true
sed -i -E 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<ip>/g; s/worker-node-[0-9A-Za-z-]+/<node>/g' "$OUT_LOCAL/pod.log"
scripts/check_no_cluster_info.sh "$OUT_LOCAL" >/dev/null && echo "結果在 $OUT_LOCAL（沒有叢集資訊）" || echo "結果在 $OUT_LOCAL，但含叢集資訊，先處理再 commit"
exit "$rc"
