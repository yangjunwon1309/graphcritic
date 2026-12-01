#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21e_run_stage.sh
PROGRAM=$ROOT/experiments/v21_1f_graph_select.py
OUT=$ROOT/outputs/robomimic/v21e/graph_select

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate-g0|gate-g1|gate-g2|eval-{50000,100000,150000,200000,250000,300000}|summary}" >&2
  exit 2
fi
STAGE=$1

require_gate() {
  local gate_name=$1
  [[ -f $OUT/gates.json ]] || { echo "v2.1.1f gate file is missing" >&2; return 4; }
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); raise SystemExit(0 if d.get(sys.argv[2],{}).get("passed") else 4)' "$OUT/gates.json" "$gate_name"
}

case "$STAGE" in
  gate-g0)
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  gate-g1)
    require_gate G0
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  gate-g2)
    require_gate G1
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  eval-*)
    require_gate G2
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  summary)
    require_gate G2
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
