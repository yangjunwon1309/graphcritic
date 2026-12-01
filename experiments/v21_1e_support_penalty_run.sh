#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
DRIVER=$ROOT/experiments/v21e_run_stage.sh
PROGRAM=$ROOT/experiments/v21_1e_support_penalty.py
OUT=$ROOT/outputs/robomimic/v21e/support_penalty
PY=$ROOT/.pixi/envs/bench/bin/python

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate|calibrate|gate-u|gate-lambda0-n4|gate-lambda0-n32|gate-lambda0-compare-n4|eval-n{4,32}-{50000,100000,150000,200000,250000,300000}|summary}" >&2
  exit 2
fi
STAGE=$1

require_gate() {
  [[ -f $OUT/gates.json ]] || { echo "v2.1.1e G0 gate is missing" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$OUT/gates.json"
}

require_g1() {
  require_gate
  "$PY" -c 'import json,sys; g=json.load(open(sys.argv[1])); raise SystemExit(0 if g.get("G1",{}).get("passed") else 4)' "$OUT/gates.json"
}

require_g2() {
  require_g1
  "$PY" -c 'import json,sys; g=json.load(open(sys.argv[1])).get("G2",{}); raise SystemExit(0 if all(str(n) in g and g[str(n)].get("passed") for n in (4,32)) else 4)' "$OUT/gates.json"
}

case "$STAGE" in
  gate)
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  calibrate)
    require_gate
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  gate-u)
    require_gate
    [[ -f $OUT/calib.json ]] || { echo "calibration is missing" >&2; exit 4; }
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  gate-lambda0-n4|gate-lambda0-n32)
    require_g1
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  gate-lambda0-compare-n4)
    [[ -f $OUT/calib.json ]] || { echo "calibration is missing" >&2; exit 4; }
    "$PY" -c 'import json,sys; g=json.load(open(sys.argv[1])); raise SystemExit(0 if g.get("G1",{}).get("passed") else 4)' "$OUT/gates.json"
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  eval-n4-*|eval-n32-*)
    require_g2
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  summary)
    require_g2
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
