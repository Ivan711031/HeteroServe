#!/usr/bin/env bash
# 產生 5060 / 4090 兩個冒煙測試 pod 的 YAML 到 k8s/smoke/rendered/
# 用法：IMAGE=vllm/vllm-openai:<tag> MODEL=Qwen/Qwen2.5-3B-Instruct scripts/render_smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."

: "${IMAGE:?請設定 IMAGE，例如 vllm/vllm-openai:<支援 sm_120 的版本>}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_LEN="${MAX_LEN:-4096}"
NODE_5060="${NODE_5060:-worker-node-28-rtx5060}"
NODE_4090="${NODE_4090:-worker-node-10-rtx4090}"

out=k8s/smoke/rendered
mkdir -p "$out"
export IMAGE MODEL GPU_MEM_UTIL MAX_LEN

render() {
  NAME="$1" NODE="$2" envsubst '${NAME} ${NODE} ${IMAGE} ${MODEL} ${GPU_MEM_UTIL} ${MAX_LEN}' \
    < k8s/smoke/vllm-smoke.yaml.tmpl > "$out/$1.yaml"
  echo "wrote $out/$1.yaml (node=$2)"
}

render vllm-smoke-5060 "$NODE_5060"
render vllm-smoke-4090 "$NODE_4090"
echo "部署前請先檢查內容，並確認已取得管理者同意。"
