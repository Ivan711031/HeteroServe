#!/usr/bin/env python3
"""選模型用的估算（不是量測）：每個候選模型放進 5060 / 4090 後，KV cache 大約剩多少 token。

    K ≈ (util × VRAM − 權重 − O) / (2 × 層數 × KV heads × head_dim × 2 bytes)

- 權重 = Hugging Face 上 *.safetensors 檔案大小總和；層數、KV heads、head_dim 取自 config.json。
- O = vLLM 的其他開銷（activation 峰值、CUDA context、CUDA graph），不知道確切值，所以列三種。
- 真正的 K 以 smoke test 時 vLLM 回報的 num_gpu_blocks × block_size 為準（sweep.py 的 _meta.json），
  拿來對照這個估算的 O。

用法：python3 analysis/kv_capacity.py [model ...]（只用標準函式庫）
"""
import json
import sys
import urllib.request

GIB = 1024 ** 3
VRAM = {"rtx5060": 8151 * 2 ** 20, "rtx4090": 24564 * 2 ** 20}  # research/env_check.md 的 nvidia-smi 總量
UTIL = 0.85  # scripts/render_smoke.sh 的預設 GPU_MEM_UTIL
OVERHEAD_GIB = (0.5, 1.0, 1.5)
MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct-AWQ",
          "Qwen/Qwen2.5-7B-Instruct-AWQ", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-4B-AWQ"]
CONV_MEDIAN = 1020 + 129  # Azure conv trace 的輸入、輸出中位數相加（scripts/fetch_azure_trace.sh）


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def kv_bytes_per_token(cfg) -> int:
    """每個 token 的 KV bytes（K 與 V、所有層、16-bit）。cfg = Hugging Face 的 config.json。"""
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    return 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * head_dim * 2


def main(models):
    print(f"util={UTIL}；K 以千 token 計；「並發」= K / {CONV_MEDIAN}（Azure conv 中位數請求）")
    print(f"{'model':32s} {'weights':>8s} {'KV/token':>9s} | " +
          " | ".join(f"{g} K@O={o}" for g in VRAM for o in OVERHEAD_GIB))
    for m in models:
        try:
            info = get(f"https://huggingface.co/api/models/{m}?blobs=true")
            cfg = get(f"https://huggingface.co/{m}/resolve/main/config.json")
        except Exception as e:  # noqa: BLE001
            print(f"{m:32s} 無法取得（{e}）")
            continue
        w = sum(s.get("size", 0) for s in info.get("siblings", []) if s["rfilename"].endswith(".safetensors"))
        kv = kv_bytes_per_token(cfg)
        cells = []
        for g, vram in VRAM.items():
            for o in OVERHEAD_GIB:
                k = (UTIL * vram - w - o * GIB) / kv
                cells.append(f"{k / 1000:6.1f}k (c≈{k / CONV_MEDIAN:4.1f})" if k > 0 else f"{'放不下':>17s}")
        print(f"{m:32s} {w / GIB:6.2f}Gi {kv / 1024:6.1f}KiB | " + " | ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
