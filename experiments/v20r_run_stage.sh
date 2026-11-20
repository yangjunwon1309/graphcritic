#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/url/graphcritic
QC=$ROOT/third_party/qc
FQL=$ROOT/third_party/fql
DQC=$ROOT/third_party/dqc
PY=$ROOT/.pixi/envs/bench/bin/python

if [[ $# -lt 1 ]]; then
  echo "usage: $0 {t1|t2 --task TASK --step STEP|t3 --method METHOD|t4}" >&2
  exit 2
fi
STAGE=$1
shift
case "$STAGE" in
  t1|t4) LABEL=$STAGE ;;
  t2) LABEL="t2_${1:-}_${2:-}_${3:-}_${4:-}" ;;
  t3) LABEL="t3_${1:-}_${2:-}_${3:-}" ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
OUT=$ROOT/outputs/robomimic/v20r
mkdir -p "$OUT/logs"

for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.0r stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do git -C "$REPO" status -sb; done \
  > "$OUT/logs/${LABEL}.clean-start.txt"
free -b > "$OUT/logs/${LABEL}.free-before.txt"
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
ABORT="$OUT/logs/${LABEL}.memory_abort.json"
TIME_LOG="$OUT/logs/${LABEL}.time.log"

systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$DQC:$ROOT:$QC" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage "v20r-${LABEL}" --memory-cap-bytes "$CAP" --abort-json "$ABORT" -- \
    "$PY" "$ROOT/experiments/v20r_dqc_td_check.py" "$STAGE" \
      --memory-cap-bytes "$CAP" --abort-json "$ABORT" "$@" \
  > "$TIME_LOG" 2>&1
