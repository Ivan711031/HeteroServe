#!/usr/bin/env python3
"""不連叢集就檢查 manifest：用 KubeRay v1.7.3 的 RayCluster CRD schema 驗證。

- k8s/kuberay/raycluster.yaml 對整份 RayCluster schema 驗證。
- k8s/smoke/rendered/*.yaml（先跑 scripts/render_*.sh）與 k8s/profiling/rendered/*.yaml（DRY_RUN=1 scripts/profile_incluster.sh）的 pod spec，對同一份 CRD 裡的 PodSpec schema 驗證
  （KubeRay 的 CRD 內嵌了完整的 Kubernetes PodSpec）。
- strict：schema 裡有列欄位的物件都不允許多餘欄位，相當於 kubectl 的 --validate=strict，可以抓到欄位名稱打錯。
  CRD 預設會默默丟掉不認得的欄位，不加這個檢查的話，打錯字也會通過。
- 檢查不到的：HAMi 的資源名稱與數值、映像是否存在、叢集准入 webhook 的改寫。

用法：.venv/bin/python scripts/validate_manifests.py   （需要 pyyaml、jsonschema；第一次會下載 CRD 並檢查 sha256）
"""
import copy
import hashlib
import sys
import urllib.request
from pathlib import Path

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parent.parent
CRD_URL = ("https://raw.githubusercontent.com/ray-project/kuberay/v1.7.3/"
           "ray-operator/config/crd/bases/ray.io_rayclusters.yaml")
CRD_SHA256 = "c44704442eef0c6721ad40c1d66782c8bd3fdab9d3344306a5820910a679baa1"  # 2026-11-23 下載時算的
CRD_CACHE = ROOT / "data" / "kuberay-v1.7.3-rayclusters.yaml"


def load_crd() -> dict:
    if not CRD_CACHE.exists():
        CRD_CACHE.parent.mkdir(exist_ok=True)
        CRD_CACHE.write_bytes(urllib.request.urlopen(CRD_URL, timeout=60).read())
    raw = CRD_CACHE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CRD_SHA256:
        sys.exit(f"CRD sha256 不符：{CRD_CACHE}（刪掉重抓；仍不符就停下來查）")
    crd = yaml.safe_load(raw)
    return next(v for v in crd["spec"]["versions"] if v["name"] == "v1")["schema"]["openAPIV3Schema"]


def strict(schema):
    """有 properties、沒有另外允許額外欄位的物件，一律 additionalProperties: false。"""
    if isinstance(schema, dict):
        if ("properties" in schema and "additionalProperties" not in schema
                and not schema.get("x-kubernetes-preserve-unknown-fields")):
            schema["additionalProperties"] = False
        for v in schema.values():
            strict(v)
    elif isinstance(schema, list):
        for v in schema:
            strict(v)
    return schema


def errors(schema, doc) -> list[str]:
    v = jsonschema.Draft7Validator(schema)
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}" for e in v.iter_errors(doc)]


def main() -> int:
    root = strict(copy.deepcopy(load_crd()))
    pod_spec = root["properties"]["spec"]["properties"]["headGroupSpec"]["properties"]["template"]["properties"]["spec"]
    bad = 0
    files = [ROOT / "k8s/kuberay/raycluster.yaml", *sorted((ROOT / "k8s/smoke/rendered").glob("*.yaml")),
             *sorted((ROOT / "k8s/profiling/rendered").glob("*.yaml"))]
    for f in files:
        for doc in yaml.safe_load_all(f.read_text()):
            if doc["kind"] == "RayCluster":
                errs = errors(root, doc)
            elif doc["kind"] == "Pod":
                errs = errors(pod_spec, doc["spec"])
            else:
                continue
            print(f"{'OK  ' if not errs else 'FAIL'} {f.relative_to(ROOT)} ({doc['kind']})")
            for e in errs:
                print(f"     {e}")
            bad += bool(errs)
    if len(files) == 1:
        print("（沒有 k8s/smoke/rendered/*.yaml；要一起檢查 pod 請先跑 scripts/render_smoke.sh、render_slices.sh）")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
