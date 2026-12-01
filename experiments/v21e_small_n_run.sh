#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21e_run_stage.sh
PROGRAM=$ROOT/experiments/v21e_small_n.py
OUT=$ROOT/outputs/robomimic/v21e/small_n

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate|eval-can|eval-square|summary}" >&2
  exit 2
fi
STAGE=$1

require_gate() {
  [[ -f $OUT/gates.json ]] || { echo "v2.1e small-N gate is missing" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$OUT/gates.json"
}

case "$STAGE" in
  gate)
    "$DRIVER" gate "$OUT" -- "$PY" "$PROGRAM" gate --output "$OUT"
    ;;
  eval-can|eval-square)
    require_gate
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --output "$OUT"
    ;;
  summary)
    require_gate
    "$DRIVER" summary "$OUT" -- "$PY" "$PROGRAM" summary --output "$OUT"
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
