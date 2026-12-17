# Cluster host environment check log (read-only)

All checks used only read-only commands (`kubectl get`, `kubectl auth can-i`, Prometheus queries, `command -v`); no resources were created, modified, or deleted.

## 2026-11-14

- The cluster host (AWS, Ubuntu 24.04) itself **has no GPU**; it is the management side of the K8s control plane (`kubernetes-admin` kubeconfig, K8s v1.29).
- The GPU nodes are all on one private subnet, with 1 GPU each:

| Type | Available | Nodes | VRAM | Driver |
|---|---|---|---|---|
| RTX 5060 | 12 | (names and addresses omitted) | 8151 MiB | 595.99.02 |
| RTX 4090 | 3 | (names and addresses omitted) | 24564 MiB | 550.144.03 |

- Unusable 4090s: 1 node (Ready, but the device plugin is stuck in ContainerCreating, available GPUs = 0); 6 nodes (NotReady, unreachable since August–September).
- GPU sharing: **HAMi 2.9** (hami-scheduler, hami-device-plugin, hami-webhook); each GPU appears as 8 `nvidia.com/gpu`, and GPU memory is limited with `libvgpu.so` (ld.so.preload).
- Cluster components: Knative, KServe, Istio, cert-manager, S3 CSI; **no Ray / KubeRay**. There is also `gpu-toleration-webhook` (admission-webhooks namespace).
- Monitoring: Prometheus in docker on the cluster host (`localhost:9090`), job `nvidia-gpu-exporter`, metrics `nvidia_smi_*`. No DCGM.
- Load: 7-day average GPU utilization about 0%, peak GPU memory about 6.5 GB (4090 node-2).
- The 5060 nodes already have the image `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime`.
- Permissions: can create pods in `test` and `gpu-workloads`, can create namespaces; no ResourceQuota.

## 2026-11-20 follow-up check

- The cluster host has `envsubst`, `git`, `python3`; **no aiohttp** (before running `profiling/sweep.py`, install it inside a venv; do not install it into the system Python).
- `~/<workspace>/KServe_test` on the cluster host has a guide to KServe + S3 model deployment (`S3_MODEL_GUIDE.md`), which can serve as a reference for keeping the model in S3.

## Still to confirm (needs the cluster administrator or an actual deployment to answer)

- ~~Whether the GPU nodes can reach the outside to download Hugging Face models~~ yes (2026-11-24, below)
- ~~Whether `nvidia.com/gpumem-percentage: 100` under HAMi lets vLLM see the whole GPU~~ yes (2026-11-24, below)
- ~~Whether the official vLLM image can run on the RTX 5060 (sm_120)~~ yes, vLLM 0.29 cu129 (2026-11-24, below)
- How the two webhooks rewrite pods (still not checked)

## 2026-11-24 First deployment on the cluster (smoke test and two debugging runs)

Result files: `results/smoke/20261124T065931Z/`, `results/debug/20261124T072336Z/`, `results/debug/20261124T080011Z/`.

- **RTX 5060 + vLLM 0.29 (cu129) works**: sm_120 is fine; under HAMi `gpumem-percentage: 100` the container sees the full 8151 MiB;
  the KV cache of Qwen2.5-1.5B BF16 is 2.22 GiB = 82,944 tokens (at most 20.25 concurrent requests of 4096 tokens); once the image is cached on node-29 and node-10, startup takes about 3 minutes.
- **The GPU nodes can reach Docker Hub, Hugging Face, and PyPI**.
- **RTX 4090 (driver 550) + CUDA 12.9 image: Error 804** (forward compatibility was attempted on non supported HW).
  Cause: the node's nvidia-container-toolkit detects that the driver is too old and automatically writes the image's `/usr/local/cuda-12.9/compat` (libcuda 575)
  into `/etc/ld.so.conf.d/00-compat-*.conf`; forward compatibility is supported only on data-center GPUs.
  Fix: at container startup, delete this configuration and rerun `ldconfig` so that the node's libcuda 550 is used instead → torch.cuda initializes, and bf16 matmul works correctly.
  This is already in `k8s/smoke/vllm-smoke.yaml.tmpl`. Confirmed later: the full vLLM stack runs on the 4090 with this fix (smoke test 2026-11-24, every 4090 run since). A bare test pod without the fix still gets Error 804 on every 4090 (seen again 2026-12-16): test nodes with the template's startup line.
- **`kubectl port-forward` does not work**: the GPU nodes do not have `socat` (required by the Docker runtime). `kubectl exec`, `logs`, and `cp` work.
- **Pod networking**: pod-to-pod on the same node ✅; Service (API server) ✅; DNS (fully qualified names) ✅; external network ✅;
  **pod IP across nodes ❌** (node-30 → the vLLM pod IP on node-29 returns 000). The cause has not been found (flannel cross-node routing? NetworkPolicy is unlikely, since flannel does not enforce it).
  Impact: in-cluster profiling must place the load pod on the same node as the pod under test; KubeRay's cross-node communication must be confirmed first.
- HAMi injects `/etc/ld.so.preload` = `/usr/local/vgpu/libvgpu.so` into the container.
- **Pod DNS is misconfigured on some nodes** (found during the first 5060 profiling on 2026-11-24): the kubelet `clusterDNS` on node-29 and node-10 is an external DNS
  (not kube-dns's `10.96.0.10`), so pods on these nodes cannot resolve in-cluster Service names; node-2 is correct. The other nodes have not been checked one by one yet.
  The load pod of `profile_incluster.sh` has been changed to `dnsPolicy: None` to specify kube-dns directly. The cluster administrator needs to be asked to fix the kubelet configuration (KubeRay will be affected too).
- **Cluster DNS is very slow** (2026-11-25): resolving Service names through kube-dns from pods on node-29 and node-10, in waves of 16 concurrent queries,
  p50 is 0.27–0.95 seconds, with timeouts of 5 / 10 / 15 seconds (on node-10, 31 of 960 queries took more than 5 seconds). It may be UDP contention in conntrack or CoreDNS itself being too slow; the cluster administrator needs to be asked to investigate.
  The load generator has been changed to resolve DNS only once (docs/research_log.md 2026-11-25).
- The two failures of the first 5060 sweep (connecting right after the Service was created, DNS failing to resolve) both happened before measurement started and produced no measurement data.

## 2026-12-03 Actual topology of the cluster network (before the multi-GPU traffic-split experiments)

- **The node addresses (INTERNAL-IP, a private subnet) are WireGuard (`wg0`), in a star topology routed through the cluster host on AWS**:
  the round trip from the cluster host to any node is about 68 ms, and between nodes it is about 135 ms (= two hops); even between the two 4090s in the same machine room it is 135 ms.
  So any cross-node traffic over the node addresses (including NodePort traffic that kube-proxy forwards to another node, and API server → kubelet) gets an extra 135 ms.
- **The nodes' physical networks connect to each other directly, with a round trip of about 0.2 ms**: flannel's `public-ip` annotation is the physical IP. The 4090s and the 5060s are on different subnets,
  but they can reach each other (which node was reached was confirmed with the node name on the kubelet certificate).
- This may also be the cause of "connecting to a pod IP across nodes fails" (flannel VXLAN goes over the physical IP); this was not investigated further.
- Impact: in the multi-GPU experiments, both the vLLM pods and the load pods use hostNetwork and connect directly to the physical IPs (`scripts/fleet_compare.sh`).
  If KubeRay is used later, Ray nodes will communicate over pod IPs or node addresses; which path is taken must be confirmed first.
- node-29 (5060) was NotReady on 2026-12-03, so node-30 and node-31 were used instead.

## 2026-12-16 Node availability (for the fleet configurations)

- 5060: nodes 28 and 29 are powered off (no heartbeat since 2026-12-03 03:03 UTC); the other ten are usable, so configurations with 12 5060s (HackMD 12/1, 12/3) and HAMi P8 cannot run. S3 ran on 10/1 in place of 12/1 (`docs/research_log.md` 2026-12-16).
- Re-checked 2026-12-17 13:21 UTC: unchanged (5060 nodes 30–39 and the 4090 nodes used for 6/3 Ready and free; 28/29 powered off).
- 4090: four nodes are usable in principle. One of them reports Ready with a free GPU, but its kubelet cannot create pod directories (`mkdir /var/lib/kubelet/pods/...: input/output error`), so no pod starts there (found 2026-12-15, 6/3 aborted before measuring).
- The two 4090 nodes checked on 2026-12-16 have the same driver (550.144.03), the same nvidia-container-toolkit (1.17.5) with identical config, and the same vLLM image digest; both need the Error 804 fix above.
- Nodes run unattended-upgrade between 06:00 and 07:00 (+08; timer at 06:00 plus up to 60 min random delay). On 2026-12-15 22:10 UTC it reloaded systemd on a 4090 node, container shims disconnected and the vLLM running there crashed. Long runs must not span this window.
