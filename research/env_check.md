# 正式機環境檢查紀錄（唯讀）

所有檢查都只用唯讀指令（`kubectl get`、`kubectl auth can-i`、Prometheus 查詢、`command -v`），沒有建立、修改或刪除任何資源。

## 2026-11-14

- 正式機 CTAI-MainServer（AWS，Ubuntu 24.04）本身**沒有 GPU**，是 K8s control plane 的管理端（`kubernetes-admin` kubeconfig，K8s v1.29）。
- GPU 節點都在 192.168.10.x，每台 1 張 GPU：

| 類型 | 可用 | 節點 | VRAM | Driver |
|---|---|---|---|---|
| RTX 5060 | 12 | worker-node-28 ~ 39（192.168.10.48–59） | 8151 MiB | 595.99.02 |
| RTX 4090 | 3 | worker-node-2 / 10 / 11（192.168.10.7 / 13 / 14） | 24564 MiB | 550.144.03 |

- 無法使用的 4090：worker-node-26（Ready，但 device plugin 卡在 ContainerCreating，可用 GPU = 0）；worker-node-24、25、4090、vastai-01~03（NotReady，8–9 月起 unreachable）。
- GPU 共享：**HAMi 2.9**（hami-scheduler、hami-device-plugin、hami-webhook），每張卡顯示為 8 個 `nvidia.com/gpu`，以 `libvgpu.so`（ld.so.preload）限制顯存。
- 叢集元件：Knative、KServe、Istio、cert-manager、S3 CSI；**沒有 Ray / KubeRay**。另有 `gpu-toleration-webhook`（admission-webhooks namespace）。
- 監控：正式機 docker 上的 Prometheus（`localhost:9090`），job `nvidia-gpu-exporter`，指標 `nvidia_smi_*`。無 DCGM。
- 負載：7 天平均 GPU 使用率約 0%，顯存最高約 6.5 GB（4090 node-2）。
- 5060 節點已有映像 `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`。
- 權限：可在 `test`、`gpu-workloads` 建 pod，可建 namespace；沒有 ResourceQuota。

## 2026-11-20 補查

- 正式機有 `envsubst`、`git`、`python3`；**沒有 aiohttp**（跑 `profiling/sweep.py` 前要在 venv 內安裝，不要裝到系統 Python）。
- `~/CTAI-Workspace/KServe_test` 有 KServe + S3 模型部署的指南（`S3_MODEL_GUIDE.md`），可參考模型放在 S3 的作法。

## 仍待確認（需要管理者或實際部署才能回答）

- GPU 節點能否連外下載 Hugging Face 模型
- HAMi 下 `nvidia.com/gpumem-percentage: 100` 是否讓 vLLM 看到整張卡
- 官方 vLLM 映像能否在 RTX 5060（sm_120）上執行（見 survey 第 6 節，社群回報有問題）
- 兩個 webhook 對 pod 的改寫行為
