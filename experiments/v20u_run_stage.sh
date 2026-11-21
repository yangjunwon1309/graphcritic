#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/url/graphcritic
QC=$ROOT/third_party/qc
DQC=$ROOT/third_party/dqc
FQL=$ROOT/third_party/fql
PY=$ROOT/.pixi/envs/bench/bin/python

if [[ $# -ne 1 || ! $1 =~ ^(d0|o1)$ ]]; then
  echo "usage: $0 {d0|o1}" >&2
  exit 2
fi
STAGE=$1
OUT=$ROOT/outputs/robomimic/square_mh/v20u
STAGE_OUT=$OUT/$STAGE

for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.0u stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done

mkdir -p "$OUT/logs" "$STAGE_OUT"
for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/${STAGE}.clean-start.txt"
free -b > "$OUT/logs/${STAGE}.free-before.txt"
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" \
  --record "$OUT/logs/memory_caps.jsonl" --print-cap)
ABORT="$OUT/logs/${STAGE}.memory_abort.json"
TIME_LOG="$OUT/logs/${STAGE}.time.log"

if [[ $STAGE == d0 ]]; then
  STAGE_ARGS=(d0 --sample-mode all_seeds --output "$STAGE_OUT")
else
  STAGE_ARGS=(o1 --output "$STAGE_OUT")
fi

systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$DQC:$ROOT:$QC" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage "v20u-${STAGE}" --memory-cap-bytes "$CAP" \
    --abort-json "$ABORT" -- \
    "$PY" "$ROOT/experiments/v20u_oracle_fix.py" "${STAGE_ARGS[@]}" \
  > "$TIME_LOG" 2>&1
