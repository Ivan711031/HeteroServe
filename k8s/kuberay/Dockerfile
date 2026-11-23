# KubeRay head / worker 共用的映像：Ray 2.60.0 + vLLM 0.29.0（ray[llm]==2.60.0 綁的 vLLM 版本）。
# 以 vLLM 官方 CUDA 12.9 映像為底：4090 節點的 driver 是 550，CUDA 13 跑不起來（見 README 的映像選擇）。
# profiling（scripts/render_*.sh 的預設 IMAGE）也用 vllm/vllm-openai:v0.29.0-x86_64-cu129，量到的數字才能拿來預測服務時的行為。
#
# 建置後推到叢集拉得到的 registry，再改 k8s/kuberay/raycluster.yaml 的 image：
#   podman build --platform linux/amd64 -t <registry>/heteroserve-ray:2.60.0-vllm0.29.0-cu129 k8s/kuberay
FROM vllm/vllm-openai:v0.29.0-x86_64-cu129

# vLLM 映像用 uv 裝到系統 Python；裝完確認 ray[llm] 沒有換掉 vLLM 或 torch 的版本
RUN uv pip install --system --no-cache "ray[serve,llm]==2.60.0" \
 && python3 -c "import ray, vllm, torch; v = (ray.__version__, vllm.__version__, torch.version.cuda); print(v); assert v[0] == '2.60.0' and v[1].startswith('0.29.0') and v[2].startswith('12.9'), v"

# 原本是 ["vllm", "serve"]；KubeRay 會自己下 ray start
ENTRYPOINT []
