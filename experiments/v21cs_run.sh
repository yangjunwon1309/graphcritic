#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21cs_run_stage.sh
PROGRAM=$ROOT/experiments/v21cs_critic_swap.py
OUT=$ROOT/outputs/robomimic/v21cs
REV1_OUT=$OUT/revision1

if [[ $# -lt 1 ]]; then
  echo "usage: $0 {gate|a1|e0b-can|e0b-square|e0c|e0d|eval-square-G-STEP|eval-square-D-STEP|eval-square-Q-STEP|eval-can-G-STEP|eval-can-D-STEP|summary|rev1-gate|rev1-e0e-on|rev1-e0e-off|rev1-e0e-check|rev1-eval-square-{G,D,Q}-STEP|rev1-summary}" >&2
  exit 2
fi
STAGE=$1
shift

run() { "$DRIVER" "$STAGE" -- "$PY" "$PROGRAM" "$@"; }
run_rev1() {
  local PROGRAM_STAGE=$1
  local RUN_STAGE=$2
  shift 2
  V21CS_STAGE_OUT="$REV1_OUT" "$DRIVER" "$RUN_STAGE" -- \
    "$PY" "$PROGRAM" "$PROGRAM_STAGE" --output "$REV1_OUT" "$@"
}

case "$STAGE" in
  rev1-gate|rev1-e0e-on|rev1-e0e-off|rev1-e0e-check|rev1-summary)
    [[ $# == 0 ]] || { echo "$STAGE takes no extra arguments" >&2; exit 2; }
    PROGRAM_STAGE=${STAGE#rev1-}
    run_rev1 "rev1-$PROGRAM_STAGE" "r1-rev1-$PROGRAM_STAGE"
    ;;
  rev1-eval-square-G-*|rev1-eval-square-D-*|rev1-eval-square-Q-*)
    IFS=- read -r _ _ _ CRITIC STEP <<< "$STAGE"
    [[ $STEP =~ ^[0-9]+$ ]] || { echo "invalid stage step: $STAGE" >&2; exit 2; }
    run_rev1 rev1-eval "r1-eval-square-$CRITIC-$STEP" --task square --critic "$CRITIC" --step "$STEP"
    ;;
  gate|a1|e0c|e0d|summary)
    [[ $# == 0 ]] || { echo "$STAGE takes no extra arguments" >&2; exit 2; }
    run "$STAGE" --output "$OUT"
    ;;
  e0b-can|e0b-square)
    [[ $# == 0 ]] || { echo "$STAGE takes no extra arguments" >&2; exit 2; }
    TASK=${STAGE#e0b-}
    run e0b --output "$OUT" --task "$TASK"
    ;;
  eval-square-G-*|eval-square-D-*|eval-square-Q-*|eval-can-G-*|eval-can-D-*)
    IFS=- read -r _ TASK CRITIC STEP <<< "$STAGE"
    [[ $STEP =~ ^[0-9]+$ ]] || { echo "invalid stage step: $STAGE" >&2; exit 2; }
    run eval --output "$OUT" --task "$TASK" --critic "$CRITIC" --step "$STEP"
    ;;
  *) echo "unknown v2.1cs stage: $STAGE" >&2; exit 2 ;;
esac
