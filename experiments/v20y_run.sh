#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/can_mg/v20y
RUN_STAGE=$ROOT/experiments/v20y_run_stage.sh
SCRIPT=$ROOT/experiments/v20y_can_mg_resim.py
ROBOMIMIC_TRAIN=$ROOT/.pixi/envs/bench/lib/python3.11/site-packages/robomimic/scripts/train.py

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate|resim|verify|prepare-r2|r2|summarize-r2}" >&2
  exit 2
fi

case "$1" in
  gate|resim|verify|prepare-r2|summarize-r2)
    "$RUN_STAGE" "$1" -- "$PY" "$SCRIPT" "$1"
    ;;
  r2)
    CONFIG=$OUT/r2_config.json
    if [[ ! -f "$CONFIG" ]]; then
      echo "missing R2 config; run prepare-r2 first" >&2
      exit 4
    fi
    "$RUN_STAGE" r2 -- "$PY" "$ROBOMIMIC_TRAIN" --config "$CONFIG"
    ;;
  *)
    echo "unknown stage: $1" >&2
    exit 2
    ;;
esac
