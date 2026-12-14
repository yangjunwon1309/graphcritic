#!/usr/bin/env bash
set -euo pipefail

cd /home/yjw/graphcritic
STAGE=$1
shift
OUT=outputs/robomimic/square_mh/v21oc/learned_arrival
mkdir -p "$OUT/logs"
CAP=$(.pixi/envs/bench/bin/python experiments/v21oc_memory.py --print-cap)
.pixi/envs/bench/bin/python experiments/v21oc_memory.py --record "$OUT/logs/memory_caps.jsonl" > "$OUT/logs/${STAGE}.free-before.txt"

set +e
nvidia-smi > "$OUT/logs/${STAGE}.nvidia-smi.txt" 2>&1
SMI_CODE=$?
set -e
GPU_OK=1
if [[ "$SMI_CODE" != 0 ]]; then GPU_OK=0; fi
printf '%s\n' "$SMI_CODE" > "$OUT/logs/${STAGE}.nvidia-smi.exit-code"
printf '%s\n' "$GPU_OK" > "$OUT/logs/${STAGE}.gpu-available"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export V21OC_MEMORY_CAP_BYTES="$CAP"
if [[ "$GPU_OK" == 0 ]]; then
  export JAX_PLATFORMS=cpu
else
  unset JAX_PLATFORMS || true
fi

.pixi/envs/bench/bin/python experiments/v21oc_memory.py --print-cap > "$OUT/logs/${STAGE}.memory-cap-bytes"
systemd-run --user --scope -p "MemoryMax=${CAP}" -- \
  .pixi/envs/bench/bin/python experiments/v21oc_watch_pss.py \
    --stage "$STAGE" --memory-cap-bytes "$CAP" \
    --abort-json "$OUT/logs/${STAGE}.abort.json" \
    --metrics-json "$OUT/logs/${STAGE}.memory.json" -- \
    /usr/bin/time -v .pixi/envs/bench/bin/python experiments/v21fq_learned_arrival.py "$@" \
    > "$OUT/logs/${STAGE}.stdout.txt" 2> "$OUT/logs/${STAGE}.time-v.txt"
