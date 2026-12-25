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
#   LOADS      改用 LP 容量的比例給速率（HackMD 12/06 的負載掃描），例如 0.5,0.65,0.8,0.9,1,1.1,1.2,1.5：
#              速率 = 比例 × plan 的 bounds.lp（Λ_max）；有設時蓋過 RATES
#   SEEDS      每個 (策略, 速率) 跑幾次、各用不同種子（預設 1；docs/model.md 10.3 的 S3 用 3）
#   POLICIES   逗號分隔（預設 rr,weighted,lp,p2c）；每個速率內的順序依速率輪換，避免固定先後。可用的名稱：
#                rr、weighted、p2c、prefix（Ray 內建 PrefixCacheAffinityRouter 的預設行為）、
#                lp、lp_rr、lp_p2c、lp_prefix（LP 選卡型、同卡型內 random / rr / p2c / prefix）、
#                lp_admit、lp_admit_rr、lp_admit_p2c、lp_admit_prefix（含退回的 LP，同卡型內同上）、
#                lp_admit_fair、lp_admit_tok（含退回的 LP，目標 = 每類同比例 / token 數）、
#                hetero、hetero_nospill、hetero_nogate、hetero_nosticky（關 2.3 B）、hetero_noprefix（關 2.3 A、B）
#                （第二階段，serving/policy.py；HETERO_ARGS 另外給參數，
#                例如 "--deadline 0.5 --profile rtx5060=11300:62208,rtx4090=43000:446640"）
#              lp_admit* 要用 analysis/fleet_plan.py --capacity 產生的 plan
#   SESSIONS   多輪對話（HackMD 2.3）：profiling/sharegpt_sessions.json；THINK = 兩輪之間的平均秒數（預設 5）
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
metrics_arg=""
if [[ -n "${FLEET_METRICS_HOST:-}" ]]; then
  host=$(PYTHONPATH=profiling python3 -c 'import os, fleet_metrics; print(fleet_metrics.private_address(os.environ["FLEET_METRICS_HOST"]))') || exit 1
  metrics_arg="--metrics-host $host"
fi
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
  local rc=$?
  if [[ $rc != 0 ]]; then  # 異常結束：刪 pod 前留下每台 vLLM 的狀態與 log 尾段（2026-12-15 6/3 有一台 vLLM 中途掛掉，pod 刪了就查不到原因）
    for p in "${pods[@]}"; do
      { kubectl -n $NS get pod "$p" -o jsonpath='{.status.phase} {.status.containerStatuses[0].state}{"\n"}'; kubectl -n $NS logs "$p" --tail=300; } 2>&1 \
        | LC_ALL=C sed -E 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<ip>/g; s/worker-node-[0-9A-Za-z-]+/<node>/g' > "$OUT_LOCAL/vllm_$p.log"
    done
  fi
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
if [[ -n "${LOADS:-}" ]]; then
  RATES=$(python3 -c 'import json,sys; lam=json.load(open(sys.argv[1]))["bounds"]["lp"]; print(",".join(f"{lam*float(x):.2f}" for x in sys.argv[2].split(",")))' "$PLAN" "$LOADS")
  echo "LOADS=$LOADS → RATES=$RATES"
fi
SEEDS="${SEEDS:-1}"
policy_args() {  # 名稱 → fleet.py 的參數
  case "$1" in
    rr|weighted|p2c|lp|lp_admit) echo "--policy $1" ;;
    prefix) echo "--policy prefix" ;;
    lp_rr|lp_p2c|lp_prefix) echo "--policy lp --intra ${1#lp_}" ;;
    lp_admit_rr|lp_admit_p2c|lp_admit_prefix) echo "--policy lp_admit --intra ${1#lp_admit_}" ;;
    lp_admit_fair) echo "--policy lp_admit --admit-weight fair" ;;
    lp_admit_tok) echo "--policy lp_admit --admit-weight tokens" ;;
    hetero) echo "--policy hetero ${HETERO_ARGS:-}" ;;
    hetero_nospill) echo "--policy hetero --no-spill ${HETERO_ARGS:-}" ;;
    hetero_nogate) echo "--policy hetero --no-gate ${HETERO_ARGS:-}" ;;
    hetero_nosticky) echo "--policy hetero --no-sticky ${HETERO_ARGS:-}" ;;
    hetero_noprefix) echo "--policy hetero --no-prefix ${HETERO_ARGS:-}" ;;
    *) echo "不認得的策略 $1" >&2; return 1 ;;
  esac
}
sess=""
if [[ -n "${SESSIONS:-}" ]]; then
  [[ -f "$SESSIONS" ]] || { echo "找不到 $SESSIONS" >&2; exit 1; }
  sess="--sessions sessions.json --think ${THINK:-5}"
  echo "SESSIONS=$SESSIONS THINK=${THINK:-5}"
fi
IFS=, read -ra R <<< "$RATES"
IFS=, read -ra P <<< "$POLICIES"
for pol in "${P[@]}"; do policy_args "$pol" >/dev/null || exit 1; done
cmd=""
for ri in "${!R[@]}"; do
  for ((s = 0; s < SEEDS; s++)); do
    for pj in "${!P[@]}"; do
      pol=${P[$(( (pj + ri + s) % ${#P[@]} ))]}
      r=${R[$ri]}
      suffix=$([[ "$SEEDS" -gt 1 ]] && echo "_s$s" || true)
      cmd+="python fleet.py ${backends[*]} --plan plan.json $(policy_args "$pol") $sess $metrics_arg --rate $r --duration $DURATION --grace $GRACE --seed $((ri * 100 + s)) --out /results/$RUN_ID/r${r}_${pol}${suffix}.csv || exit \$?; sleep $PAUSE; "
    done
  done
done
[[ "$POLICIES" == *lp_admit* ]] && cmd="pip install --no-cache-dir -q --disable-pip-version-check numpy==2.5.5 scipy==1.18.1 || exit 95; $cmd"
EXPERIMENT_JSON=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$cmd")
kubectl -n $NS create configmap heteroserve-fleet-code --from-file=profiling/sweep.py --from-file=profiling/fleet.py \
  --from-file=profiling/fleet_metrics.py \
  --from-file=serving/policy.py --from-file=analysis/upper_bound.py \
  --from-file=plan.json="$PLAN" ${SESSIONS:+--from-file=sessions.json="$SESSIONS"} \
  --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts --field-manager=heteroserve -f - || exit 1  # sessions.json can exceed the 256 KiB annotation limit of client-side apply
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
