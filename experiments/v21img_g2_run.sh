#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
SIM=$ROOT/.pixi/envs/bench/bin/python
EMB=/home/yjw/BOOST/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python
OUT=$ROOT/outputs/robomimic/v21img
G2=$OUT/graph_g2
SCRIPT=$ROOT/experiments/v21img_g2.py
WATCH=$ROOT/experiments/v21img_watch_pss.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export GRAPHCRITIC_ROOT=$ROOT V21IMG_ROOT=$OUT BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined
export PYTHONPATH="$OUT/boost_src:$ROOT:$ROOT/experiments:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql"

run_stage() {
  local stage=$1
  shift
  local cap stamp path gpu_monitor status=0
  if (( $(df -B1 --output=avail "$OUT" | tail -1) < 5000000000 )); then
    echo "Disk space below 5 GB" >&2
    return 1
  fi
  cap=$(awk '/^MemAvailable:/ {printf "%.0f", $2 * 1024 * .80; exit}' /proc/meminfo)
  stamp=$(date +%s%N)
  path="$G2/logs/$stage.$stamp"
  mkdir -p "$G2/logs"
  printf '\n- %s START %s MemoryMax=%s\n' "$(date -Is)" "$stage" "$cap" | tee -a "$G2/progress.md"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 >"$path.gpu-mib.txt" 2>/dev/null &
  gpu_monitor=$!
  trap 'kill "$gpu_monitor" 2>/dev/null || true' EXIT
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env V21IMG_MEMORY_MAX_BYTES="$cap" \
    "$SIM" "$WATCH" --stage "$stage" --memory-cap-bytes "$cap" \
    --abort-json "$path.abort.json" --metrics-json "$path.memory.json" -- \
    /usr/bin/time -v "$@" 2>&1 | tee "$path.log" || status=$?
  kill "$gpu_monitor" 2>/dev/null || true
  wait "$gpu_monitor" 2>/dev/null || true
  trap - EXIT
  printf -- '- %s END %s exit=%s\n' "$(date -Is)" "$stage" "$status" | tee -a "$G2/progress.md"
  return "$status"
}

case "${1:-}" in
  --dry-run) printf '%s\n' 'distance-check sqwo' 'distance-check sqwb' 'tables sqwo' 'tables sqwb' 'phi baseline sqwo/sqwb' 'phi initial sqwo/sqwb' \
    'psi (pool 7x7 on demand)' 'search' 'graph and labels (B)' 'eval_teacher (C after B)' \
    'fixed φ; cφ × cψ sweep for each eligible ψ' 'C up to four times' 'report' ;;
  distance-check|tables|phi|phi-score|psi-task|graph-fit|graph-bridges|graph-tau|sweep-psi-fit|sweep-base|sweep-task|sweep-materialize|final-build)
    run_stage "$1-${2:-all}" "$EMB" "$SCRIPT" "$@" ;;
  report|final-report)
    run_stage "$1" "$EMB" "$SCRIPT" "$@" ;;
  psi|search|graph|labels|teacher|run|final-run)
    "$EMB" "$SCRIPT" "$@" ;;
  label-rows|goal-rows)
    action=$1
    task=$2
    shift 2
    if [[ $action == label-rows ]]; then
      run_stage "$action-$task" "$EMB" "$ROOT/experiments/v21img_learn.py" labels "$task" "$@"
    else
      run_stage "$action-$task" "$SIM" "$ROOT/experiments/v21img_sim.py" goals "$task" "$@"
    fi ;;
  eval-teacher)
    task=$2
    shift 2
    run_stage "eval-teacher-$task" "$SIM" "$ROOT/experiments/v21img_sim.py" eval_teacher "$task" \
      "$EMB" "$ROOT/experiments/v21img_learn.py" "$@" ;;
  pooled7)
    run_stage "pooled7-$2" "$SIM" "$ROOT/experiments/v21img_sim.py" embed "$2" \
      "$EMB" "$ROOT/experiments/v21img_learn.py" --grid 7 --graph-dir "$G2/$2" ;;
  *) echo "usage: $0 [--dry-run | distance-check TASK | tables TASK]" >&2; exit 2 ;;
esac
