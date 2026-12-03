#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21cs_run_stage.sh
PROGRAM=$ROOT/experiments/v21cs_critic_swap.py
OUT=$ROOT/outputs/robomimic/v21cs

if [[ $# -lt 1 ]]; then
  echo "usage: $0 {gate|a1|e0b-can|e0b-square|e0c|e0d|eval-square-G-STEP|eval-square-D-STEP|eval-square-Q-STEP|eval-can-G-STEP|eval-can-D-STEP|summary}" >&2
  exit 2
fi
STAGE=$1
shift

run() { "$DRIVER" "$STAGE" -- "$PY" "$PROGRAM" "$@"; }

case "$STAGE" in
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
