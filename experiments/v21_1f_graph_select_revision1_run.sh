#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21e_run_stage.sh
PROGRAM=$ROOT/experiments/v21_1f_graph_select_revision1.py
OUT=$ROOT/outputs/robomimic/v21e/graph_select/revision1

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate-g0|prepare-can|eval-{square,can}-n{4,8,32}-{50000,...,300000}|summary}" >&2
  exit 2
fi
STAGE=$1

require_json_gate() {
  local file=$1 key=$2
  [[ -f $file ]] || { echo "required gate file is missing: $file" >&2; return 4; }
  "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2]); ok=v.get("passed",False) if isinstance(v,dict) else bool(v); raise SystemExit(0 if ok else 4)' "$file" "$key"
}

case "$STAGE" in
  gate-g0)
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  prepare-can)
    require_json_gate "$OUT/gates_revision1.json" passed
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  eval-*)
    IFS=- read -r _ TASK NPART STEP <<< "$STAGE"
    N=${NPART#n}
    if [[ $TASK == square ]]; then
      require_json_gate "$OUT/gates_revision1.json" passed
      require_json_gate "$ROOT/outputs/robomimic/v21e/graph_select/gates.json" G1
      require_json_gate "$ROOT/outputs/robomimic/v21e/graph_select/gates.json" G2
    elif [[ $TASK == can ]]; then
      require_json_gate "$OUT/gates_can.json" passed
    else
      echo "unknown evaluation task: $TASK" >&2
      exit 2
    fi
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE" --task "$TASK" --n "$N" --step "$STEP"
    ;;
  summary)
    require_json_gate "$OUT/gates_revision1.json" passed
    require_json_gate "$OUT/gates_can.json" passed
    "$DRIVER" "$STAGE" "$OUT" -- "$PY" "$PROGRAM" "$STAGE"
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
