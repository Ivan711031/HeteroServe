#!/usr/bin/env bash
# 本機模擬器上的多卡分流比較（不用 GPU）：起 serving/fake_vllm.py 當 2 張 5060 + 1 張 4090，用 profiling/fleet.py 跑。
# 用來在送上叢集前檢查策略的程式與相對趨勢；**結果不是實測**，只放在 results/emulator/。
#
# 用法：RATES=18,24,30,36 POLICIES=weighted,lp,p2c,hetero DURATION=90 scripts/emu_fleet.sh
#   PLAN      分流計畫（預設 results/fleet/plan_2x5060_1x4090.json）
#   EXTRA     給 fleet.py 的其他參數（例如 "--deadline 0.5"）
#   SPEED     模擬器的時間縮放（預設 1 = 跟參數一樣快）
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
RATES=${RATES:-18,24,30,36}
POLICIES=${POLICIES:-weighted,lp,p2c,hetero}
DURATION=${DURATION:-90}
PLAN=${PLAN:-results/fleet/plan_2x5060_1x4090.json}
SPEED=${SPEED:-1}
OUT=${OUT:-results/emulator/$(date -u +%Y%m%dt%H%M%Sz)-fleet}
mkdir -p "$OUT"
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
"$PY" serving/fake_vllm.py --port 18101 --gpu rtx5060 --speed "$SPEED" >"$OUT/fake_5060a.log" 2>&1 & pids+=($!)
"$PY" serving/fake_vllm.py --port 18102 --gpu rtx5060 --speed "$SPEED" >"$OUT/fake_5060b.log" 2>&1 & pids+=($!)
"$PY" serving/fake_vllm.py --port 18103 --gpu rtx4090 --speed "$(python3 -c "print($SPEED*3.7)")" --kv-tokens 595520 \
  >"$OUT/fake_4090.log" 2>&1 & pids+=($!)
sleep 2
{ echo "emulator run (serving/fake_vllm.py), NOT measured data"; echo "git $(git rev-parse --short HEAD)"; date -u; \
  echo "RATES=$RATES POLICIES=$POLICIES DURATION=$DURATION SPEED=$SPEED PLAN=$PLAN EXTRA=${EXTRA:-}"; } >"$OUT/README.txt"
IFS=, read -ra rs <<<"$RATES"; IFS=, read -ra ps <<<"$POLICIES"
for r in "${rs[@]}"; do
  for p in "${ps[@]}"; do
    "$PY" profiling/fleet.py --backend rtx5060=http://127.0.0.1:18101 --backend rtx5060=http://127.0.0.1:18102 \
      --backend rtx4090=http://127.0.0.1:18103 --plan "$PLAN" --policy "$p" --rate "$r" --duration "$DURATION" \
      --grace 60 ${EXTRA:-} --out "$OUT/r${r}_${p}.csv" | tail -1
  done
done
echo "$OUT"
