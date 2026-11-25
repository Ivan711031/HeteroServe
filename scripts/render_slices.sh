#!/usr/bin/env bash
# HAMi 切片實驗（docs/model_v2_nu.md 第 7 節）：在同一張 4090 上產生 K 個 vLLM pod 的 YAML 到 k8s/smoke/rendered/
# 用法：[K=3] [MODE=free|capped] [MODEL=...] [NODE=...] scripts/render_slices.sh
#   free   gpucores=0：不限算力，K 個 pod 靠 driver 的 time-slicing 搶
#   capped gpucores=floor(100/K)：HAMi-core 把每個 pod 的使用率節流在上限以下
# 每個 pod 的顯存 = floor(100/K)% × 24564 MiB；K=3 時約 8106 MiB，跟 5060 的 8151 MiB 差不多，
# 所以「4090 切 3 份」可以直接跟實體 5060 比較。
# 節點要放得下 K 個 pod 的 CPU / 記憶體 request（範本每個 4 CPU、16Gi），部署前用 kubectl describe node 確認。
set -euo pipefail
cd "$(dirname "$0")/.."

K="${K:-3}"
MODE="${MODE:-free}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.29.0-x86_64-cu129}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_LEN="${MAX_LEN:-4096}"
NODE="${NODE:-worker-node-10-rtx4090}"
GPUMEM_PCT=$((100 / K))
case "$MODE" in
  free) GPUCORES=0 ;;
  capped) GPUCORES=$((100 / K)) ;;
  *) echo "MODE 要是 free 或 capped" >&2; exit 1 ;;
esac

out=k8s/smoke/rendered
mkdir -p "$out"
export IMAGE MODEL GPU_MEM_UTIL MAX_LEN GPUMEM_PCT GPUCORES
for i in $(seq 1 "$K"); do
  name="vllm-slice-k$K-$MODE-$i"
  NAME="$name" NODE="$NODE" envsubst '${NAME} ${NODE} ${IMAGE} ${MODEL} ${GPU_MEM_UTIL} ${MAX_LEN} ${GPUMEM_PCT} ${GPUCORES}' \
    < k8s/smoke/vllm-smoke.yaml.tmpl > "$out/$name.yaml"
  echo "wrote $out/$name.yaml (node=$NODE gpumem=${GPUMEM_PCT}% gpucores=$GPUCORES)"
done
echo "部署前請先檢查內容，並確認已取得管理者同意。"
