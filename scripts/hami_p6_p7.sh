#!/usr/bin/env bash
# HAMi slicing P6 / P7, unattended (docs/model_v2_nu.md 7.3; details fixed in docs/research_log.md 2026-12-14).
# Run on the cluster host from the repo root, detached so it does not depend on the laptop that started it:
#   NODE=<4090 node> nohup setsid bash scripts/hami_p6_p7.sh > hami_driver.log 2>&1 < /dev/null &
# Order: A whole 4090 (P6 denominator) → free slices (P6, P7) → capped slices (P7, P6 descriptive); about 2.5 hours.
# Verdicts afterwards: analysis/estimate.py p6 / p7; figures: analysis/hami_figures.py (README Step 3).
# Progress: hami_status (one line per step; last line FINISHED or ABORTED ...).
# Only touches pods / services it creates itself in the heteroserve namespace, on one 4090 node.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.bin:$PATH"   # optional: put an envsubst replacement in .bin/ if the host has none
NS=heteroserve
: "${NODE:?set NODE to the 4090 node to use}"
STATUS=hami_status
VLLM_PODS="vllm-smoke-4090 vllm-slice-k3-free-1 vllm-slice-k3-free-2 vllm-slice-k3-free-3 vllm-slice-k3-capped-1 vllm-slice-k3-capped-2 vllm-slice-k3-capped-3"

status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }

cleanup() {
  status "cleanup: deleting this driver's pods / services"
  for p in $(kubectl -n $NS get pods --no-headers -o custom-columns=N:.metadata.name 2>/dev/null | grep -E '^loadgen-.*-rtx4090-(whole|free|capped)'); do
    kubectl -n $NS delete pod "$p" --ignore-not-found --wait=false
  done
  kubectl -n $NS delete pod $VLLM_PODS --ignore-not-found --wait=false
  kubectl -n $NS delete svc $VLLM_PODS --ignore-not-found --wait=false
}
abort() { status "ABORTED: $*"; cleanup; exit 1; }
trap 'abort "signal"' INT TERM HUP

# GPU pods on NODE that are not ours → the GPU is shared with someone else → stop (results would be contaminated)
foreign_gpu() {
  kubectl get pods -A --field-selector spec.nodeName=$NODE -o json | python3 -c '
import json, sys
for p in json.load(sys.stdin)["items"]:
    if p["metadata"]["namespace"] == "heteroserve" or p["status"].get("phase") not in ("Pending", "Running"):
        continue
    if any("nvidia.com/gpu" in (c.get("resources", {}).get("limits") or {}) for c in p["spec"]["containers"]):
        print(p["metadata"]["namespace"] + "/" + p["metadata"]["name"])'
}
check_node() {
  local f; f=$(foreign_gpu)
  [[ -z "$f" ]] || abort "foreign GPU pod on the node: $f"
}

deploy() {  # deploy rendered vLLM pods and wait until Ready
  for p in "$@"; do kubectl apply -f "k8s/smoke/rendered/$p.yaml" || abort "apply $p"; done
  for p in "$@"; do
    kubectl -n $NS wait --for=condition=Ready "pod/$p" --timeout=1800s || abort "$p not Ready in 30 min"
  done
  status "ready: $*"
}
undeploy() {
  kubectl -n $NS delete pod "$@" --ignore-not-found --wait=false
  for p in "$@"; do kubectl -n $NS wait --for=delete "pod/$p" --timeout=600s 2>/dev/null; done
  status "deleted: $*"
}

run() {  # run <target> <label> <mode> <args> [timeout]
  local target=$1 label=$2 mode=$3 args=$4 to=${5:-1800}
  if [[ $mode == loadgen ]]; then
    TARGET=$target GPU=$label MODE=loadgen LOADGEN_ARGS="$args" TIMEOUT=$to scripts/profile_incluster.sh
  else
    TARGET=$target GPU=$label MODE=sweep SWEEP_ARGS="$args" TIMEOUT=$to scripts/profile_incluster.sh
  fi
}
latest() { ls -td results/profiling/*-"$1" 2>/dev/null | head -1; }

# P6: three slices at once; t0 of the three must be within 10 s (pre-registered), one retry
p6() {  # p6 <mode> <tag> <rate> <class>
  local mode=$1 tag=$2 rate=$3 cls=$4 try
  for try in 1 2; do
    check_node
    status "P6 $mode $tag (try $try): 3 slices × $rate req/s $cls"
    local pids=() start_at=$(( $(date +%s) + 120 ))   # all three start together (load pods start at different speeds)
    for i in 1 2 3; do
      run vllm-slice-k3-$mode-$i rtx4090-$mode-s$i-$tag loadgen "--rate $rate --classes $cls --duration 300 --start-at $start_at" > /dev/null 2>&1 &
      pids+=($!); sleep 1
    done
    local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    local spread
    spread=$(python3 - "$(latest loadgen-rtx4090-$mode-s1-$tag)" "$(latest loadgen-rtx4090-$mode-s2-$tag)" "$(latest loadgen-rtx4090-$mode-s3-$tag)" <<'PY'
import glob, json, sys
t = [json.load(open(glob.glob(d + "/*_meta.json")[0]))["t0_epoch"] for d in sys.argv[1:]]
print(f"{max(t) - min(t):.1f}")
PY
) || spread=999
    status "P6 $mode $tag done: exit=$rc t0 spread=${spread}s"
    if [[ $rc == 0 ]] && python3 -c "import sys; sys.exit(0 if float('$spread') <= 10 else 1)"; then return 0; fi
    status "P6 $mode $tag: failed or t0 spread > 10 s, $([[ $try == 1 ]] && echo retrying || echo giving up)"
  done
}

# P7: victim = slice 1; alone, then with slices 2 and 3 fully loaded
p7() {  # p7 <mode>
  local mode=$1
  check_node
  status "P7 $mode alone"
  run vllm-slice-k3-$mode-1 rtx4090-$mode-v-alone sweep "--in-lens 128 --out-lens 512 --concurrency 1" 1500 > /dev/null 2>&1
  status "P7 $mode alone done: exit=$?"
  check_node
  status "P7 $mode loaded: neighbours 2, 3 at 12 req/s 128:1024 for 600 s"
  local pids=()
  for i in 2 3; do
    # --timeout 120 only shortens the neighbours' drain after sending stops; the queue stays full while sending
    run vllm-slice-k3-$mode-$i rtx4090-$mode-n$i loadgen "--rate 12 --classes 128:1024 --duration 600 --timeout 120" 1800 > /dev/null 2>&1 &
    pids+=($!)
  done
  sleep 90   # load pod start (~30 s) + 60 s of load before the victim starts
  local t_start=$(date +%s)
  run vllm-slice-k3-$mode-1 rtx4090-$mode-v-loaded sweep "--in-lens 128 --out-lens 512 --concurrency 1" 1500 > /dev/null 2>&1
  local rc=$? took=$(( $(date +%s) - t_start ))
  status "P7 $mode loaded done: exit=$rc victim took ${took}s (must be < ~540 s to stay inside the neighbours' 600 s)"
  for p in "${pids[@]}"; do wait "$p"; done
  status "P7 $mode neighbours done"
}

: > "$STATUS"
status "start: node=$NODE git=$(git rev-parse --short HEAD)"
check_node

# ---- A: whole 4090 ----
NODE_4090=$NODE scripts/render_smoke.sh > /dev/null || abort "render_smoke"
deploy vllm-smoke-4090
check_node; status "A whole decode 36 req/s"
run vllm-smoke-4090 rtx4090-whole-dec loadgen "--rate 36 --classes 128:1024 --duration 300" > /dev/null 2>&1; status "A decode done: exit=$?"
check_node; status "A whole prefill 24 req/s"
run vllm-smoke-4090 rtx4090-whole-pre loadgen "--rate 24 --classes 3072:64 --duration 300" > /dev/null 2>&1; status "A prefill done: exit=$?"
undeploy vllm-smoke-4090

# ---- B + C: free ----
K=3 MODE=free NODE=$NODE scripts/render_slices.sh > /dev/null || abort "render_slices free"
deploy vllm-slice-k3-free-1 vllm-slice-k3-free-2 vllm-slice-k3-free-3
p6 free dec 12 128:1024
p6 free pre 8 3072:64
p7 free
undeploy vllm-slice-k3-free-1 vllm-slice-k3-free-2 vllm-slice-k3-free-3

# ---- D: capped (P7 first: it carries the prediction; P6 capped is descriptive) ----
K=3 MODE=capped NODE=$NODE scripts/render_slices.sh > /dev/null || abort "render_slices capped"
deploy vllm-slice-k3-capped-1 vllm-slice-k3-capped-2 vllm-slice-k3-capped-3
p7 capped
p6 capped dec 12 128:1024
p6 capped pre 8 3072:64
undeploy vllm-slice-k3-capped-1 vllm-slice-k3-capped-2 vllm-slice-k3-capped-3

cleanup
status "FINISHED"
