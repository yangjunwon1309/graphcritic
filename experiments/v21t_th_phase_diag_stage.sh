#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(printenv GRAPHCRITIC_ROOT 2>/dev/null || true)
if [[ -z "$ROOT" ]]; then ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd); fi
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/tool_hang_ph/v21t_th_gc/diag_phase
WATCH=$ROOT/experiments/v21t_th_gc_watch_pss.py
MEMORY=$ROOT/experiments/v21t_th_gc_memory.py
DIAG=$ROOT/experiments/v21t_th_phase_diag.py

if [[ $# -ne 1 ]]; then
  echo "usage: $0 {input|progress|edges|paths|counterfactual}" >&2
  exit 2
fi
STAGE=$1
cd "$ROOT"

assert_clean() {
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
      echo "dirty worktree blocks stage: $REPO" >&2
      git -C "$REPO" status -sb >&2
      return 3
    fi
  done
  [[ $(git -C "$ROOT" branch --show-current) == v2.1t-th-gc ]] || {
    echo "root branch is not v2.1t-th-gc" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/qc" branch --show-current) == graph-critic ]] || {
    echo "QC branch is not graph-critic" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/dqc" branch --show-current) == graph-critic ]] || {
    echo "DQC branch is not graph-critic" >&2; return 3;
  }
  for REPO in "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    REL=third_party/$(basename "$REPO")
    [[ $(git -C "$REPO" rev-parse HEAD) == $(git -C "$ROOT" rev-parse "HEAD:$REL") ]] || {
      echo "submodule HEAD does not match root pointer: $REL" >&2; return 3;
    }
  done
}

assert_clean
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/$STAGE.clean-start.txt"
free -b > "$OUT/logs/$STAGE.free-before.txt"
CAP=$("$PY" "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
RESOURCE=$OUT/logs/$STAGE.resources.json
TIME_LOG=$OUT/logs/$STAGE.time-v.txt
set +e
systemd-run --user --scope -p "MemoryMax=$CAP""B" \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$ROOT:$ROOT/third_party/qc:$ROOT/third_party/dqc:$ROOT/third_party/fql" \
  "$PY" "$WATCH" --stage "$STAGE" --memory-cap-bytes "$CAP" \
    --resource-json "$RESOURCE" -- \
    /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false \
      PYTHONPATH="$ROOT:$ROOT/third_party/qc:$ROOT/third_party/dqc:$ROOT/third_party/fql" \
      "$PY" "$DIAG" "$STAGE" \
  > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/$STAGE.exit-code"
exit "$STATUS"
