#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python

if [[ $# -lt 3 ]]; then
  echo "usage: $0 STAGE OUTPUT_DIR -- COMMAND [ARGS...]" >&2
  exit 2
fi
STAGE=$1
OUTPUT_DIR=$2
shift 2
[[ ${1:-} == -- ]] || { echo "expected -- before command" >&2; exit 2; }
shift

for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.1t Tool Hang stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
mkdir -p "$OUTPUT_DIR/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  git -C "$REPO" status -sb
done > "$OUTPUT_DIR/logs/${STAGE}.clean-start.txt"
free -b > "$OUTPUT_DIR/logs/${STAGE}.free-before.txt"
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUTPUT_DIR/logs/memory_caps.jsonl" --print-cap)
ABORT="$OUTPUT_DIR/logs/${STAGE}.memory_abort.json"
TIME_LOG="$OUTPUT_DIR/logs/${STAGE}.time.log"
GPU_LOG="$OUTPUT_DIR/logs/${STAGE}.gpu-memory.csv"
GPU_BEFORE="$OUTPUT_DIR/logs/${STAGE}.gpu-before.csv"
GPU_PROCS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv)
printf '%s\n' "$GPU_PROCS" > "$GPU_BEFORE"
if [[ $(printf '%s\n' "$GPU_PROCS" | tail -n +2 | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
  echo "GPU compute process detected; refusing to start $STAGE" >&2
  exit 5
fi
printf 'timestamp,gpu_index,used_gpu_memory\n' > "$GPU_LOG"
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env V20_MEMORY_CAP_BYTES="$CAP" V20_ABORT_JSON="$ABORT" \
  MUJOCO_GL=egl JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$ROOT:$ROOT/third_party/qc:$ROOT/third_party/dqc:$ROOT/third_party/fql" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage "v21t-th-${STAGE}" --memory-cap-bytes "$CAP" --abort-json "$ABORT" -- "$@" \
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
printf '%s\n' "$STATUS" > "$OUTPUT_DIR/logs/${STAGE}.exit_code"
exit "$STATUS"
