#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
QC=$ROOT/third_party/qc
FQL=$ROOT/third_party/fql
DQC=$ROOT/third_party/dqc
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/v21c_diag

if [[ $# -lt 2 ]]; then
  echo "usage: $0 LABEL STAGE [--task TASK] [--actor ACTOR]" >&2
  exit 2
fi
LABEL=$1
STAGE=$2
shift 2
SAFE_LABEL=${LABEL//[^a-zA-Z0-9_.-]/_}
SAFE_STAGE=${STAGE//[^a-zA-Z0-9_.-]/_}

for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks v2.1c diagnostics stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$QC" "$FQL" "$DQC"; do git -C "$REPO" status -sb; done > "$OUT/logs/${SAFE_LABEL}.clean-start.txt"
free -b > "$OUT/logs/${SAFE_LABEL}.free-before.txt"
CAP=$($PY "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/${SAFE_LABEL}.memory_cap.jsonl" --print-cap)
ABORT="$OUT/logs/${SAFE_LABEL}.memory_abort.json"
TIME_LOG="$OUT/logs/${SAFE_LABEL}.time.log"
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env V20_MEMORY_CAP_BYTES="$CAP" V20_ABORT_JSON="$ABORT" \
  MUJOCO_GL=egl JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$ROOT:$QC:$DQC:$FQL" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage "v21c-diag-${SAFE_LABEL}" --memory-cap-bytes "$CAP" --abort-json "$ABORT" -- \
    "$PY" "$ROOT/experiments/v21c_diagnostics.py" --stage "$STAGE" --output "$OUT" "$@" \
  > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/${SAFE_LABEL}.exit_code"
exit "$STATUS"
