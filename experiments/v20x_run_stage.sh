#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/url/graphcritic
QC=$ROOT/third_party/qc
DQC=$ROOT/third_party/dqc
FQL=$ROOT/third_party/fql
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/can_mg/v20x

if [[ $# -lt 2 ]]; then
  echo "usage: $0 STAGE -- COMMAND [ARGS...]" >&2
  exit 2
fi
STAGE=$1
shift
if [[ ${1:-} != -- ]]; then
  echo "expected -- before stage command" >&2
  exit 2
fi
shift

for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.0x stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/${STAGE}.clean-start.txt"
free -b > "$OUT/logs/${STAGE}.free-before.txt"
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" \
  --record "$OUT/logs/memory_caps.jsonl" --print-cap)
ABORT="$OUT/logs/${STAGE}.memory_abort.json"
TIME_LOG="$OUT/logs/${STAGE}.time.log"

systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env V20X_MEMORY_CAP_BYTES="$CAP" V20X_ABORT_JSON="$ABORT" \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$ROOT:$QC:$DQC" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage "v20x-${STAGE}" --memory-cap-bytes "$CAP" \
    --abort-json "$ABORT" -- "$@" \
  > "$TIME_LOG" 2>&1
