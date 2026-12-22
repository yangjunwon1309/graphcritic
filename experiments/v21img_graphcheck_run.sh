#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
SIM=$ROOT/.pixi/envs/bench/bin/python
EMB=/home/yjw/BOOST/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python
OUT=$ROOT/outputs/robomimic/v21img/graph_check
WATCH=$ROOT/experiments/v21img_watch_pss.py
METRICS=$ROOT/experiments/v21img_graphcheck.py
PCA=$ROOT/experiments/v21img_graphcheck_pca.py
mkdir -p "$OUT/logs" "$OUT/g1" "$OUT/g2" "$OUT/g3"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export GRAPHCRITIC_ROOT=$ROOT V21IMG_ROOT=$ROOT/outputs/robomimic/v21img
export PYTHONPATH="$ROOT:$ROOT/experiments:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:/home/yjw/BOOST/boost/perception/object_pose_graph"

run_stage() {
  local name=$1 interpreter=$2; shift 2
  local cap log metrics abort
  local -a stage_env=()
  if [[ $name == g2_* || $name == g3_* ]]; then
    stage_env+=("V21AB_WORKERS=${V21AB_WORKERS:-6}")
  fi
  cap=$(awk '/^MemAvailable:/ {printf "%.0f", $2 * 1024 * 0.80; exit}' /proc/meminfo)
  [[ $cap -gt 0 ]] || { echo "cannot read MemAvailable" >&2; return 2; }
  log="$OUT/logs/${name}.time-v.txt"
  metrics="$OUT/logs/${name}.memory.json"
  abort="$OUT/logs/${name}.memory-abort.json"
  echo "$(date -Is) START $name MemoryMax=$cap" | tee -a "$OUT/progress.md"
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
      GRAPHCRITIC_ROOT="$ROOT" V21IMG_ROOT="$ROOT/outputs/robomimic/v21img" \
      V21IMG_MEMORY_MAX_BYTES="$cap" PYTHONPATH="$PYTHONPATH" "${stage_env[@]}" \
      "$SIM" "$WATCH" --stage "$name" --memory-cap-bytes "$cap" \
        --abort-json "$abort" --metrics-json "$metrics" -- \
        /usr/bin/time -v "$interpreter" "$@" >"$log" 2>&1
  echo "$(date -Is) DONE $name" | tee -a "$OUT/progress.md"
}

for task in sqwo sqwb; do
  [[ -f "$OUT/g1/$task/pca.json" ]] || run_stage "${task}_pca" "$EMB" "$PCA" "$task"
  [[ -f "$OUT/g1/$task/metrics.json" ]] || run_stage "${task}_metrics" "$SIM" "$METRICS" metrics "$task"
done

for task in sqwo sqwb; do
  [[ -f "$OUT/g2/$task/summary.json" ]] || {
    export V21AB_WORKERS=6
    run_stage "g2_${task}" "$SIM" "$METRICS" eval "$task" g2
  }
done

for task in sqwo sqwb; do
  if "$SIM" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["successes"] >= (32 if d["task"] == "sqwo" else 38) else 1)' "$OUT/g2/$task/summary.json"; then
    echo "$task G2 passed; G3 not required"
  else
    [[ -f "$OUT/g3/$task/summary.json" ]] || {
      export V21AB_WORKERS=6
      run_stage "g3_${task}" "$SIM" "$METRICS" eval "$task" g3
    }
  fi
done

[[ -f "$OUT/report_summary.json" ]] || run_stage report "$SIM" "$METRICS" report
