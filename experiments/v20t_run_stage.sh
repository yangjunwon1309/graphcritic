#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/url/graphcritic
QC=$ROOT/third_party/qc
DQC=$ROOT/third_party/dqc
FQL=$ROOT/third_party/fql
PY=$ROOT/.pixi/envs/bench/bin/python

if [[ $# -ne 1 || ! $1 =~ ^(o1|o2)$ ]]; then
  echo "usage: $0 {o1|o2}" >&2
  exit 2
fi
STAGE=$1
OUT=$ROOT/outputs/robomimic/square_mh/v20t

for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.0t stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done

mkdir -p "$OUT/logs" "$OUT/rollouts/$STAGE"
for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/${STAGE}.clean-start.txt"
free -b > "$OUT/logs/${STAGE}.free-before.txt"
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" \
  --record "$OUT/logs/memory_caps.jsonl" --print-cap)
ABORT="$OUT/logs/${STAGE}.memory_abort.json"
TIME_LOG="$OUT/logs/${STAGE}.time.log"

systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$ROOT:$QC:$DQC" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage "v20t-${STAGE}" --memory-cap-bytes "$CAP" \
    --abort-json "$ABORT" -- \
    "$PY" "$ROOT/experiments/v20t_oracle_lookahead.py" \
      --variant "$STAGE" --output "$OUT/rollouts/$STAGE" \
  > "$TIME_LOG" 2>&1
