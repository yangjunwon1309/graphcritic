#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
SIM=$ROOT/.pixi/envs/bench/bin/python
EMB=/home/yjw/BOOST/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python
OUT=$ROOT/outputs/robomimic/v21img
WATCH=$ROOT/experiments/v21img_watch_pss.py
SIM_SCRIPT=$ROOT/experiments/v21img_sim.py
LEARN_SCRIPT=$ROOT/experiments/v21img_learn.py
REPORT_SCRIPT=$ROOT/experiments/v21img_report.py
TASKS=(sqwo sqwb)
STAGES=(input_gate)
for task in "${TASKS[@]}"; do
  for stage in embed graph labels goals gtheta eval_teacher; do STAGES+=("${task}_${stage}"); done
done
STAGES+=(report_mid)
for task in "${TASKS[@]}"; do
  STAGES+=("${task}_tokens" "${task}_train_final" "${task}_train_bc")
  for step in 25000 50000 75000 100000; do STAGES+=("${task}_eval_final_${step}"); done
  for step in 25000 50000 75000 100000; do STAGES+=("${task}_eval_bc_${step}"); done
  STAGES+=("${task}_cleanup")
done
STAGES+=(report_final)

dry_run=0
if [[ ${1:-} == --dry-run ]]; then dry_run=1; shift; fi
if [[ $# -gt 0 ]]; then
  selected=$1
  found=0
  for s in "${STAGES[@]}"; do [[ $s == "$selected" ]] && found=1; done
  [[ $found == 1 ]] || { echo "unknown stage: $selected" >&2; exit 2; }
fi
if [[ $dry_run == 1 ]]; then
  i=0
  for s in "${STAGES[@]}"; do i=$((i+1)); printf '%02d %s\n' "$i" "$s"; done
  [[ ${#STAGES[@]} == 39 ]] || { echo "stage count is ${#STAGES[@]}, expected 39" >&2; exit 3; }
  exit 0
fi

mkdir -p "$OUT/logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export GRAPHCRITIC_ROOT=$ROOT V21IMG_ROOT=$OUT
export BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined
export PYTHONPATH="$ROOT:$ROOT/experiments:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql:/home/yjw/BOOST/boost/perception/object_pose_graph"

run_command() {
  local stage=$1; shift
  local cap stage_log abort metrics
  local -a fileflag=()
  cap=$(awk '/^MemAvailable:/ {printf "%.0f", $2 * 1024 * 0.80; exit}' /proc/meminfo)
  [[ $cap -gt 0 ]] || { echo "cannot read MemAvailable" >&2; return 2; }
  stage_log="$OUT/logs/${stage}.time-v.txt"
  abort="$OUT/logs/${stage}.memory-abort.json"
  metrics="$OUT/logs/${stage}.memory.json"
  if [[ $stage == *_tokens || $stage == *_train_final || $stage == *_train_bc ]]; then fileflag=(--file-map-adjusted); fi
  printf '%s\n' "$(date -Is) START $stage MemoryMax=$cap" | tee -a "$OUT/progress.md"
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
    GRAPHCRITIC_ROOT="$ROOT" V21IMG_ROOT="$OUT" V21IMG_MEMORY_MAX_BYTES="$cap" PYTHONPATH="$PYTHONPATH" \
    "$SIM" "$WATCH" --stage "$stage" --memory-cap-bytes "$cap" \
      --abort-json "$abort" --metrics-json "$metrics" "${fileflag[@]}" -- \
      /usr/bin/time -v "$@" >"$stage_log" 2>&1
  printf '%s\n' "$(date -Is) DONE $stage" | tee -a "$OUT/progress.md"
}

run_stage() {
  local stage=$1 task action
  case "$stage" in
    input_gate) run_command "$stage" "$SIM" "$REPORT_SCRIPT" input-gate; return ;;
    report_mid) run_command "$stage" "$EMB" "$REPORT_SCRIPT" mid; return ;;
    report_final) run_command "$stage" "$EMB" "$REPORT_SCRIPT" final; return ;;
  esac
  task=${stage%%_*}; action=${stage#*_}
  case "$action" in
    tokens)
      local gate="$OUT/graph_check/gate.json"
      if [[ ! -f "$gate" ]] || ! "$SIM" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("passed") is True else 1)' "$gate"; then
        echo "graph gate not passed"
        exit 0
      fi
      run_command "$stage" "$SIM" "$SIM_SCRIPT" "$action" "$task" "$EMB" "$LEARN_SCRIPT" ;;
    embed|eval_teacher|eval_final_*|eval_bc_*)
      run_command "$stage" "$SIM" "$SIM_SCRIPT" "$action" "$task" "$EMB" "$LEARN_SCRIPT" ;;
    graph|labels|train_final|train_bc|cleanup)
      run_command "$stage" "$EMB" "$LEARN_SCRIPT" "$action" "$task" ;;
    goals|gtheta)
      run_command "$stage" "$SIM" "$SIM_SCRIPT" "$action" "$task" ;;
    *) echo "unsupported stage dispatch: $stage" >&2; return 2 ;;
  esac
}

start=${1:-}
start_index=0
if [[ -n $start ]]; then
  for i in "${!STAGES[@]}"; do if [[ ${STAGES[$i]} == "$start" ]]; then start_index=$i; break; fi; done
fi
for i in "${!STAGES[@]}"; do
  (( i >= start_index )) || continue
  run_stage "${STAGES[$i]}"
done
