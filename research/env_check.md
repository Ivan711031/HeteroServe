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

## 2026-11-24 第一次在叢集上部署（冒煙測試與兩次除錯）

結果檔：`results/smoke/20261124T065931Z/`、`results/debug/20261124T072336Z/`、`results/debug/20261124T080011Z/`。

- **RTX 5060 + vLLM 0.29（cu129）可以跑**：sm_120 正常；HAMi `gpumem-percentage: 100` 下容器內看到完整 8151 MiB；
  Qwen2.5-1.5B BF16 的 KV cache 2.22 GiB = 82,944 token（4096 token 的請求最多 20.25 個同時）；image 已在 node-29、node-10 快取後，啟動約 3 分鐘。
- **GPU 節點能連 Docker Hub、Hugging Face、PyPI**。
- **RTX 4090（driver 550）+ CUDA 12.9 映像：Error 804**（forward compatibility was attempted on non supported HW）。
  原因：節點的 nvidia-container-toolkit 發現 driver 太舊，自動把映像內的 `/usr/local/cuda-12.9/compat`（libcuda 575）
  寫進 `/etc/ld.so.conf.d/00-compat-*.conf`；forward compatibility 只支援資料中心卡。
  解法：容器啟動時刪掉這個設定、重跑 `ldconfig`，改用節點的 libcuda 550 → torch.cuda 可初始化、bf16 matmul 正常。
  已寫進 `k8s/smoke/vllm-smoke.yaml.tmpl`。**vLLM 整套能不能在這個條件下跑，還要再測一次。**
- **`kubectl port-forward` 不能用**：GPU 節點沒有 `socat`（Docker runtime 需要）。`kubectl exec`、`logs`、`cp` 可以用。
- **pod 網路**：同節點 pod 互連 ✅；Service（API server）✅；DNS（完整名稱）✅；對外網路 ✅；
  **跨節點連 pod IP ❌**（node-30 → node-29 的 vLLM pod IP 回 000）。原因未查明（flannel 跨節點路由？NetworkPolicy 不太可能，flannel 不執行）。
  影響：叢集內 profiling 要把負載 pod 放在被測 pod 同一台；KubeRay 的跨節點通訊要先確認。
- HAMi 在容器內注入 `/etc/ld.so.preload` = `/usr/local/vgpu/libvgpu.so`。
- **部分節點的 pod DNS 設錯**（2026-11-24 第一次 5060 profiling 時發現）：node-29、node-10 的 kubelet `clusterDNS` 是外部 DNS
  （不是 kube-dns 的 `10.96.0.10`），所以這些節點上的 pod 查不到叢集內的 Service 名稱；node-2 是對的。其他節點還沒逐一查。
  `profile_incluster.sh` 的負載 pod 已改成 `dnsPolicy: None` 直接指定 kube-dns。要請管理者修 kubelet 設定（KubeRay 也會受影響）。
- **叢集 DNS 很慢**（2026-11-25）：在 node-29、node-10 的 pod 裡用 kube-dns 查 Service 名稱，每波 16 個同時查詢，
  p50 0.27–0.95 秒，有 5 / 10 / 15 秒的逾時（node-10 960 次中 31 次超過 5 秒）。可能是 conntrack 的 UDP 競爭或 CoreDNS 本身太慢，要請管理者查。
  負載產生器已改成只查一次 DNS（docs/research_log.md 2026-11-25）。
- 第一次 5060 sweep 的兩次失敗（Service 剛建立就連、DNS 查不到）都發生在量測開始前，沒有產生量測資料。

## 2026-12-03 叢集網路的實際拓撲（多卡分流實驗前）

- **節點位址（INTERNAL-IP，`192.168.10.x`）是 WireGuard（`wg0`），而且是星狀、繞經 AWS 上的正式機**：
  正式機到任一節點來回約 68 ms，節點之間約 135 ms（= 兩段），連同一個機房的兩台 4090 之間也是 135 ms。
  所以任何走節點位址的跨節點流量（含 kube-proxy 轉到別台的 NodePort、API server → kubelet）都多 135 ms。
- **節點的實體網路彼此直通，來回約 0.2 ms**：flannel 的 `public-ip` 註記就是實體 IP。4090 與 5060 在不同網段，
  但互相連得到（用 kubelet 憑證上的節點名稱確認過連到的是哪一台）。
- 這也可能是「跨節點連 pod IP 不通」的原因（flannel VXLAN 走實體 IP），沒有再查。
- 影響：多卡實驗的 vLLM 與負載 pod 都用 hostNetwork、直接連實體 IP（`scripts/fleet_compare.sh`）。
  若之後用 KubeRay，Ray 節點之間會用 pod IP 或節點位址，要先確認走的是哪一條路。
- node-29（5060）在 2026-12-03 是 NotReady，改用 node-30、node-31。
