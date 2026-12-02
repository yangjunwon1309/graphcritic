#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21t_toolhang_bc_eval_stage.sh
OUT=$ROOT/outputs/robomimic/tool_hang_ph/v21t_th

if [[ $# -ne 1 ]]; then
  echo "usage: $0 {gate|eval-50000|eval-100000|eval-150000|eval-200000|eval-250000|eval-300000|summary}" >&2
  exit 2
fi
STAGE=$1
run_stage() {
  local stage=$1
  shift
  "$DRIVER" "$stage" "$OUT" -- "$PY" "$ROOT/experiments/v21t_toolhang_bc_eval.py" "$@"
}

case "$STAGE" in
  gate)
    run_stage gate gate
    ;;
  eval-*)
    STEP=${STAGE#eval-}
    run_stage "$STAGE" eval --step "$STEP"
    ;;
  summary)
    run_stage summary summary
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
