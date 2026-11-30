#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/square_mh/v2.1.1a
WATCH=$ROOT/experiments/v19_run_with_watch.py
MEMORY=$ROOT/experiments/v20_memory.py
QC=$ROOT/third_party/qc
DQC=$ROOT/third_party/dqc
FQL=$ROOT/third_party/fql

if [[ $# -lt 3 ]]; then
  echo "usage: $0 STAGE {gpu|cpu} -- COMMAND [ARGS...]" >&2
  exit 2
fi
STAGE=$1
MODE=$2
shift 2
[[ ${1:-} == -- ]] || { echo "expected -- before command" >&2; exit 2; }
shift
[[ $MODE == gpu || $MODE == cpu ]] || { echo "mode must be gpu or cpu" >&2; exit 2; }

for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.1.1a stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do git -C "$REPO" status -sb; done > "$OUT/logs/${STAGE}.clean-start.txt"
free -b > "$OUT/logs/${STAGE}.free-before.txt"
CAP=$("$PY" "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
ABORT="$OUT/logs/${STAGE}.memory_abort.json"
TIME_LOG="$OUT/logs/${STAGE}.time.log"
GPU_LOG="$OUT/logs/${STAGE}.gpu-before.csv"
if [[ $MODE == gpu ]]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$GPU_LOG"
  cat "$GPU_LOG"
  if [[ $(tail -n +2 "$GPU_LOG" | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
    echo "GPU process detected; refusing stage $STAGE" >&2
    exit 5
  fi
fi
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env V20_MEMORY_CAP_BYTES="$CAP" V20_ABORT_JSON="$ABORT" \
  MUJOCO_GL=egl JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$ROOT:$QC:$DQC:$FQL" \
  "$PY" "$WATCH" --stage "v211a-${STAGE}" --memory-cap-bytes "$CAP" \
  --abort-json "$ABORT" -- "$@" > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/${STAGE}.exit_code"
cat "$TIME_LOG"
exit "$STATUS"
