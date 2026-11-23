#!/usr/bin/env bash
# 產生 5060 / 4090 兩個冒煙測試 pod 的 YAML 到 k8s/smoke/rendered/
# 用法：[IMAGE=...] [MODEL=...] scripts/render_smoke.sh（預設 IMAGE 見 README 的映像選擇表）
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${IMAGE:-vllm/vllm-openai:v0.29.0-x86_64-cu129}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_LEN="${MAX_LEN:-4096}"
NODE_5060="${NODE_5060:-worker-node-28-rtx5060}"
NODE_4090="${NODE_4090:-worker-node-10-rtx4090}"
GPUMEM_PCT=100 GPUCORES=100   # 整張卡獨佔；切片用 scripts/render_slices.sh

out=k8s/smoke/rendered
mkdir -p "$out"
export IMAGE MODEL GPU_MEM_UTIL MAX_LEN GPUMEM_PCT GPUCORES

render() {
  NAME="$1" NODE="$2" envsubst '${NAME} ${NODE} ${IMAGE} ${MODEL} ${GPU_MEM_UTIL} ${MAX_LEN} ${GPUMEM_PCT} ${GPUCORES}' \
    < k8s/smoke/vllm-smoke.yaml.tmpl > "$out/$1.yaml"
  echo "wrote $out/$1.yaml (node=$2)"
}

render vllm-smoke-5060 "$NODE_5060"
render vllm-smoke-4090 "$NODE_4090"
echo "部署前請先檢查內容，並確認已取得管理者同意。"
