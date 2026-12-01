#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21e_run_stage.sh
PROGRAM=$ROOT/experiments/v21_1d_selection_ood_diagnostic.py
OUT=$ROOT/outputs/robomimic/v21e/selection_ood_diag

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate|replay-can|replay-square|analyze-can|analyze-square|summary}" >&2
  exit 2
fi
STAGE=$1

require_gate() {
  [[ -f $OUT/gates.json ]] || { echo "selection OOD input gate is missing" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$OUT/gates.json"
}

require_replay() {
  local TASK=$1
  [[ -f $OUT/replay_${TASK}.json ]] || { echo "$TASK R0 replay record is missing" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$OUT/replay_${TASK}.json"
}

case "$STAGE" in
  gate)
    if [[ -f $OUT/gates.json ]]; then
      echo "input gate has already run; preserve it and do not overwrite: $OUT/gates.json" >&2
      exit 4
    fi
    DRIVER_STAGE=gate
    if [[ -d $OUT ]]; then DRIVER_STAGE=gate-retry; fi
    "$DRIVER" "$DRIVER_STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  replay-can|replay-square)
    require_gate
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  analyze-can)
    require_gate
    require_replay can
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  analyze-square)
    require_gate
    require_replay square
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  summary)
    require_gate
    require_replay can
    require_replay square
    [[ -f $OUT/metrics_can.json && -f $OUT/metrics_square.json ]] || {
      echo "task metrics are missing" >&2; exit 4;
    }
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
