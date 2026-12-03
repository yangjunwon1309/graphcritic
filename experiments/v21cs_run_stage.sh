#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=${V21CS_STAGE_OUT:-$ROOT/outputs/robomimic/v21cs}

if [[ $# -lt 2 ]]; then
  echo "usage: $0 STAGE -- COMMAND [ARGS...]" >&2
  exit 2
fi
STAGE=$1
shift
[[ ${1:-} == -- ]] || { echo "expected -- before command" >&2; exit 2; }
shift

for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.1cs stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/${STAGE}.clean-start.txt"
free -b > "$OUT/logs/${STAGE}.free-before.txt"
GPU_BEFORE=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits)
printf '%s\n' "$GPU_BEFORE" > "$OUT/logs/${STAGE}.gpu-before.csv"
if [[ -n "$GPU_BEFORE" ]]; then
  echo "GPU compute process present before stage: $GPU_BEFORE" >&2
  exit 4
fi
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
ABORT="$OUT/logs/${STAGE}.memory_abort.json"
TIME_LOG="$OUT/logs/${STAGE}.time.log"
GPU_LOG="$OUT/logs/${STAGE}.gpu-memory.csv"
printf 'timestamp,gpu_index,used_gpu_memory\n' > "$GPU_LOG"

set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env V20_MEMORY_CAP_BYTES="$CAP" V20_ABORT_JSON="$ABORT" \
  MUJOCO_GL=egl JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$ROOT/third_party/dqc:$ROOT:$ROOT/third_party/qc:$ROOT/third_party/fql:$ROOT/experiments" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage "v21cs-${STAGE}" --memory-cap-bytes "$CAP" --abort-json "$ABORT" -- "$@" \
  > "$TIME_LOG" 2>&1 &
SYSTEMD_PID=$!
(
  while kill -0 "$SYSTEMD_PID" 2>/dev/null; do
    STAMP=$(date +%s.%N)
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null \
      | awk -F, -v stamp="$STAMP" '{idx=$1; mem=$2; gsub(/[[:space:]]/, "", idx); gsub(/^[[:space:]]+|[[:space:]]+$/, "", mem); print stamp "," idx "," mem}'
    sleep 1
  done
) >> "$GPU_LOG" 2>&1 &
GPU_MONITOR_PID=$!
wait "$SYSTEMD_PID"
STATUS=$?
kill "$GPU_MONITOR_PID" 2>/dev/null || true
wait "$GPU_MONITOR_PID" 2>/dev/null || true
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/${STAGE}.exit_code"
exit "$STATUS"
