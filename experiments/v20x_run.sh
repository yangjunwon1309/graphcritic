#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/can_mg/v20x
RUN_STAGE=$ROOT/experiments/v20x_run_stage.sh
ROBOMIMIC_TRAIN=$ROOT/.pixi/envs/bench/lib/python3.11/site-packages/robomimic/scripts/train.py

if [[ $# != 1 ]]; then
  echo "usage: $0 {prepare-b1|b1|summarize-b1}" >&2
  exit 2
fi

case "$1" in
  prepare-b1)
    "$RUN_STAGE" prepare-b1 -- "$PY" "$ROOT/experiments/v20x_can_mg.py" prepare-b1
    ;;
  b1)
    CONFIG=$OUT/b1_config.json
    if [[ ! -f "$CONFIG" ]]; then
      echo "missing b1 config; run prepare-b1 first" >&2
      exit 4
    fi
    "$RUN_STAGE" b1 -- "$PY" "$ROBOMIMIC_TRAIN" --config "$CONFIG"
    ;;
  summarize-b1)
    "$RUN_STAGE" summarize-b1 -- "$PY" "$ROOT/experiments/v20x_can_mg.py" summarize-b1
    ;;
  *)
    echo "unknown stage: $1" >&2
    exit 2
    ;;
esac
