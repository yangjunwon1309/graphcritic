#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
OUT=$ROOT/outputs/robomimic/transport_mh/v21t_mh_gc
PY=$ROOT/.pixi/envs/bench/bin/python

if [[ $# -lt 3 ]]; then
  echo "usage: $0 STAGE -- COMMAND [ARGS...]" >&2
  exit 2
fi
STAGE=$1
shift
[[ ${1:-} == -- ]] || { echo "expected -- before command" >&2; exit 2; }
shift

for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
    echo "dirty worktree blocks stage: $REPO" >&2
    git -C "$REPO" status -sb >&2
    exit 3
  fi
done
[[ $(git -C "$ROOT" branch --show-current) == v2.1t-mh-gc ]] || { echo "wrong root branch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/qc" branch --show-current) == graph-critic ]] || { echo "wrong QC branch" >&2; exit 3; }
[[ $(git -C "$ROOT/third_party/dqc" branch --show-current) == graph-critic ]] || { echo "wrong DQC branch" >&2; exit 3; }
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/${STAGE}.clean-start.txt"
free -b > "$OUT/logs/${STAGE}.free-before.txt"
CAP=$($PY "$ROOT/experiments/v21t_mh_gc_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
RESOURCE=$OUT/logs/${STAGE}.resources.json
TIME_LOG=$OUT/logs/${STAGE}.time.log
set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  "$PY" "$ROOT/experiments/v21t_mh_gc_watch_pss.py" \
    --stage "$STAGE" --memory-cap-bytes "$CAP" --resource-json "$RESOURCE" -- \
    /usr/bin/time -v env MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
    V21T_MH_GC_MEMORY_CAP_BYTES="$CAP" PYTHONPATH="$ROOT:$ROOT/third_party/qc:$ROOT/third_party/dqc:$ROOT/third_party/fql" \
    "$@" > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/${STAGE}.exit_code"
exit "$STATUS"
