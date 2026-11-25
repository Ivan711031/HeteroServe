#!/usr/bin/env bash
# Q4（docs/model.md 第 6 節）：Ray Serve 本身的延遲。
# 同一張卡、同一個映像與引擎參數，依序量：
#   A. 直接打 vllm serve（k8s/smoke/vllm-smoke.yaml.tmpl）
#   B. 經過 Ray Serve LLM 的 OpenAI app（k8s/q4/ray-serve-pod.yaml.tmpl）
# 兩次都用 scripts/profile_incluster.sh 的 closed-loop sweep：c=1、每個輸入區間 200 筆、輸出 64 token，
# 負載 pod 放在同一個節點。報告各輸入區間 TTFT（與 TPOT）中位數的差（描述性，不是預測）。
#
# 用法（在正式機上、repo 根目錄）：
#   NODE=<5060 節點名稱> GPU=rtx5060 scripts/q4_ray_overhead.sh
# 其他環境變數：Q4_ARGS（覆寫 sweep 參數）、RAY_VERSION（預設 2.60.0，跟 k8s/kuberay 一致）、ONLY=direct|ray
#
# 會改動叢集：在 heteroserve namespace 依序建立 / 刪除兩個 GPU pod（同時最多一個）與負載 pod。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
NS=heteroserve
: "${NODE:?要設定 NODE（GPU 節點名稱，kubectl get nodes）}"
: "${GPU:?要設定 GPU（例如 rtx5060）}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.29.0-x86_64-cu129}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_LEN="${MAX_LEN:-4096}"
RAY_VERSION="${RAY_VERSION:-2.60.0}"
Q4_ARGS="${Q4_ARGS:---in-lens 128,512,1024,2048,3072 --out-lens 64 --concurrency 1 --requests-per-point 200 --rounds 1}"
ONLY="${ONLY:-}"
out=k8s/q4/rendered
mkdir -p "$out"

current=""
cleanup() { [[ -n "$current" ]] && kubectl -n $NS delete pod "$current" --ignore-not-found --wait=true; }
trap cleanup EXIT

wait_ready() {  # 等 pod Ready（Ray 要先裝套件、下載模型，最多 25 分鐘）
  if ! kubectl -n $NS wait --for=condition=Ready "pod/$1" --timeout=1500s; then
    echo "== $1 沒有 Ready，log 最後 40 行："
    kubectl -n $NS logs "$1" --tail=40 2>&1 | LC_ALL=C sed -E 's/([0-9]{1,3}\.){3}[0-9]{1,3}/<ip>/g; s/worker-node-[0-9A-Za-z-]+/<node>/g'
    return 1
  fi
}

run_one() {  # run_one <pod 名稱> <yaml> <GPU 標記>
  local name=$1 yaml=$2 tag=$3
  current=$name
  kubectl apply -f "$yaml" || return 1
  wait_ready "$name" || return 1
  kubectl -n $NS logs "$name" 2>&1 | grep -m1 "^versions" || true
  echo "== $(date -u +%FT%TZ) 開始量 $tag"
  TARGET="$name" GPU="$tag" MODE=sweep SWEEP_ARGS="$Q4_ARGS" scripts/profile_incluster.sh
  local rc=$?
  kubectl -n $NS delete pod "$name" --wait=true
  current=""
  return $rc
}

kubectl apply -f k8s/namespace.yaml -f k8s/networkpolicy.yaml || exit 1
rc=0
if [[ "$ONLY" != ray ]]; then
  # A：直接打 vLLM。pod 名稱不同於 vllm-smoke-*，避免跟其他實驗撞名
  NAME=q4-direct-$GPU NODE=$NODE IMAGE=$IMAGE MODEL=$MODEL GPU_MEM_UTIL=$GPU_MEM_UTIL MAX_LEN=$MAX_LEN GPUMEM_PCT=100 GPUCORES=100 \
    envsubst '${NAME} ${NODE} ${IMAGE} ${MODEL} ${GPU_MEM_UTIL} ${MAX_LEN} ${GPUMEM_PCT} ${GPUCORES}' \
    < k8s/smoke/vllm-smoke.yaml.tmpl | sed 's/stage: smoke/stage: q4/' > "$out/q4-direct-$GPU.yaml"
  run_one "q4-direct-$GPU" "$out/q4-direct-$GPU.yaml" "$GPU-direct" || rc=1
fi
if [[ "$ONLY" != direct ]]; then
  NAME=q4-ray-$GPU NODE=$NODE IMAGE=$IMAGE MODEL=$MODEL GPU_MEM_UTIL=$GPU_MEM_UTIL MAX_LEN=$MAX_LEN RAY_VERSION=$RAY_VERSION \
    envsubst '${NAME} ${NODE} ${IMAGE} ${MODEL} ${GPU_MEM_UTIL} ${MAX_LEN} ${RAY_VERSION}' \
    < k8s/q4/ray-serve-pod.yaml.tmpl > "$out/q4-ray-$GPU.yaml"
  run_one "q4-ray-$GPU" "$out/q4-ray-$GPU.yaml" "$GPU-rayserve" || rc=1
fi
echo "== $(date -u +%FT%TZ) Q4 結束 rc=$rc；結果在 results/profiling/*-sweep-$GPU-direct 與 *-sweep-$GPU-rayserve"
exit $rc
