#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21e_run_stage.sh
PROGRAM=$ROOT/experiments/v21wb.py
OUT=$ROOT/outputs/robomimic/v21wb

if [[ $# -lt 1 ]]; then
  echo "usage: $0 {data|audit|graph|support|b0|train|verify-train|g4|eval|select|e1|summary} ..." >&2
  exit 2
fi
STAGE=$1
shift

run_stage() {
  local name=$1
  shift
  "$DRIVER" "v21wb-${name}" "$OUT" -- "$PY" "$PROGRAM" "$@"
}

gpu_free() {
  local name=$1 output
  mkdir -p "$OUT/logs"
  output=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv)
  printf '%s\n' "$output" > "$OUT/logs/${name}.gpu-before.csv"
  if [[ $(printf '%s\n' "$output" | tail -n +2 | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
    echo "GPU compute process detected; refusing to start $name" >&2
    printf '%s\n' "$output" >&2
    return 5
  fi
}

case "$STAGE" in
  data|audit|graph|support|b0|g4)
    [[ $# == 1 ]] || { echo "$STAGE requires TASK" >&2; exit 2; }
    TASK=$1
    if [[ $STAGE == b0 || $STAGE == g4 ]]; then
      gpu_free "${STAGE}-${TASK}"
    fi
    run_stage "$STAGE-$TASK" "$STAGE" --task "$TASK"
    ;;
  train)
    [[ $# == 2 ]] || { echo "train requires TASK CONDITION" >&2; exit 2; }
    TASK=$1; CONDITION=$2
    gpu_free "train-${TASK}-${CONDITION,,}"
    run_stage "train-${TASK}-${CONDITION,,}" train --task "$TASK" --condition "$CONDITION"
    ;;
  verify-train)
    [[ $# == 2 ]] || { echo "verify-train requires TASK CONDITION" >&2; exit 2; }
    TASK=$1; CONDITION=$2
    if [[ $CONDITION == GRAPH ]]; then gpu_free "verify-train-${TASK}-${CONDITION,,}"; fi
    run_stage "verify-train-${TASK}-${CONDITION,,}" verify-train --task "$TASK" --condition "$CONDITION"
    ;;
  eval)
    [[ $# == 5 ]] || { echo "eval requires TASK SPLIT CONDITION N STEP" >&2; exit 2; }
    TASK=$1; SPLIT=$2; CONDITION=$3; N=$4; STEP=$5
    gpu_free "eval-${TASK}-${SPLIT}-${CONDITION,,}-n${N}-${STEP}"
    run_stage "eval-${TASK}-${SPLIT}-${CONDITION,,}-n${N}-${STEP}" eval \
      --task "$TASK" --split "$SPLIT" --condition "$CONDITION" --n "$N" --step "$STEP"
    ;;
  select)
    [[ $# == 2 ]] || { echo "select requires TASK CONDITION" >&2; exit 2; }
    run_stage "select-$1-${2,,}" select --task "$1" --condition "$2"
    ;;
  e1)
    [[ $# == 1 ]] || { echo "e1 requires TASK" >&2; exit 2; }
    run_stage "e1-$1" e1 --task "$1"
    ;;
  summary)
    [[ $# == 0 ]] || { echo "summary takes no arguments" >&2; exit 2; }
    run_stage summary summary
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
