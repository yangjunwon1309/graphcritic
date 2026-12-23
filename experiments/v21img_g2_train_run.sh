#!/usr/bin/env bash
set -uo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
SIM=$ROOT/.pixi/envs/bench/bin/python
EMB=/home/yjw/BOOST/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python
LEARN=$ROOT/experiments/v21img_learn.py
SIM_SCRIPT=$ROOT/experiments/v21img_sim.py
HELPER=$ROOT/experiments/v21img_g2_train.py
WATCH=$ROOT/experiments/v21img_watch_pss.py
OUT=$ROOT/outputs/robomimic/v21img
FINAL=$OUT/graph_g2/final
LOGS=$FINAL/logs

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export GRAPHCRITIC_ROOT=$ROOT V21IMG_ROOT=$OUT BOOST_DATASET=gray BOOST_GRAY_VARIANT=combined
export PYTHONPATH="$OUT/boost_src:$ROOT:$ROOT/experiments:$ROOT/third_party/dqc:$ROOT/third_party/qc:$ROOT/third_party/fql"

mkdir -p "$LOGS"
if [[ ${1:-} == --dry-run ]]; then
  cat <<EOF
branch v2.1img; fixed graph and labels only; no graph/label rebuild
labels-check sqwo, sqwb
tokens sqwo (recover complete temp if valid, otherwise render)
smoke train final 200, smoke train bc 200, evaluate each at seed 1000/horizon 400, remove only _smoke after pass
sqwo: train_final 100k -> train_bc 100k -> eval final 100k,75k,50k,25k -> eval bc 100k,75k,50k,25k
sqwb: tokens -> train_final 100k -> train_bc 100k -> eval final 100k,75k,50k,25k -> eval bc 100k,75k,50k,25k
each failed stage gets one retry; later independent stages continue
report -> commit Report v2.1img-g2 policy training
EOF
  exit 0
fi

run_attempt() {
  local stage=$1 filemap=$2
  shift 2
  local cap stamp base gpu_pid status=0 observer_pid=""
  cap=$(awk '/^MemAvailable:/ {printf "%.0f", $2 * 1024 * .80; exit}' /proc/meminfo)
  if (( $(df -B1 --output=avail "$OUT" | tail -1) < 5000000000 )); then
    echo "Disk space below 5 GB" >&2
    return 1
  fi
  stamp=$(date +%s%N)
  base="$LOGS/$stage.$stamp"
  printf '\n- %s START %s MemoryMax=%s PssFileAdjusted=%s\n' "$(date -Is)" "$stage" "$cap" "$filemap" | tee -a "$FINAL/progress.md"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 >"$base.gpu-mib.txt" 2>/dev/null &
  gpu_pid=$!
  if [[ $stage == train-sqwo-final.attempt* ]]; then
    (
      while :; do
        if [[ -f "$base.log" ]] && grep -q 'resume_1000=1' "$base.log"; then
          step_seconds=$(awk '/resume_1000=1/ {for (i=1; i<=NF; i++) if ($i ~ /^step_seconds=/) {sub(/^step_seconds=/, "", $i); print $i}}' "$base.log" | tail -1)
          gpu_summary=$(awk -F, '{u=$1; gsub(/[^0-9]/, "", u); if (u != "") {sum+=u; count++}} END {if (count) printf "%.1f,%d", sum/count, count; else print "n/a,0"}' "$base.gpu-mib.txt")
          printf -- '- %s RESUME1000 %s step_seconds=%s gpu_util_avg_pct=%s gpu_samples=%s\n' \
            "$(date -Is)" "$stage" "$step_seconds" "${gpu_summary%,*}" "${gpu_summary#*,}" >>"$FINAL/progress.md"
          exit 0
        fi
        sleep 1
      done
    ) &
    observer_pid=$!
  fi
  local -a watch_args=(--stage "$stage" --memory-cap-bytes "$cap"
    --abort-json "$base.abort.json" --metrics-json "$base.memory.json")
  if [[ $filemap == 1 ]]; then watch_args+=(--file-map-adjusted); fi
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    env V21IMG_MEMORY_MAX_BYTES="$cap" \
    "$SIM" "$WATCH" "${watch_args[@]}" -- \
    /usr/bin/time -v "$@" 2>&1 | tee "$base.log"
  status=${PIPESTATUS[0]}
  if [[ -n "$observer_pid" ]]; then
    kill "$observer_pid" 2>/dev/null || true
    wait "$observer_pid" 2>/dev/null || true
  fi
  kill "$gpu_pid" 2>/dev/null || true
  wait "$gpu_pid" 2>/dev/null || true
  printf -- '- %s END %s exit=%s\n' "$(date -Is)" "$stage" "$status" | tee -a "$FINAL/progress.md"
  return "$status"
}

run_stage() {
  local stage=$1 filemap=$2 attempt status=1 max_attempts=2
  shift 2
  [[ $stage == smoke-* ]] && max_attempts=1
  for ((attempt=1; attempt<=max_attempts; attempt++)); do
    if run_attempt "$stage.attempt${attempt}" "$filemap" "$@"; then
      return 0
    else
      status=$?
      printf '%s\t%s\t%d\n' "$stage" "$attempt" "$status" >>"$FINAL/stage_failures.tsv"
    fi
  done
  return "$status"
}

record_skip() { printf '%s\tSKIPPED\t%s\n' "$1" "$2" >>"$FINAL/stage_failures.tsv"; }

label_ok=1
for task in sqwo sqwb; do
  if [[ -f "$FINAL/$task/label_check.json" ]]; then
    echo "labels-check-$task already completed; reuse"
  elif ! run_stage "labels-check-$task" 0 "$SIM" "$HELPER" labels-check "$task"; then
    label_ok=0
  fi
done

run_tokens() {
  local task=$1
  if [[ -f "$OUT/$task/tokens.done.json" && -f "$OUT/$task/tokens.npy" && -f "$OUT/$task/tokens_summary.json" ]]; then
    echo "tokens-$task already completed; reuse"
    return 0
  fi
  if [[ $task == sqwo ]]; then
    run_stage "tokens-$task-reuse" 1 "$SIM" "$HELPER" reuse-sqwo-temp --emb "$EMB" --learn "$LEARN"
  else
    run_stage "tokens-$task" 1 "$SIM" "$HELPER" tokens "$task" --no-verify --emb "$EMB" --learn "$LEARN"
  fi
}

run_train() {
  local task=$1 policy=$2 out="$FINAL/$1/policy/$2"
  local command=train_bc
  [[ $policy == final ]] && command=train_final
  run_stage "train-$task-$policy" 1 "$EMB" "$LEARN" "$command" "$task" \
    --graph-dir "$FINAL/$task/graph" --labels-dir "$FINAL/$task/labels" --out-dir "$out" \
    --steps 100000 --checkpoints 25000 50000 75000 100000
}

run_smoke_train() {
  local policy=$1 command=train_bc
  [[ $policy == final ]] && command=train_final
  run_stage "smoke-train-$policy" 1 "$EMB" "$LEARN" "$command" sqwo \
    --graph-dir "$FINAL/sqwo/graph" --labels-dir "$FINAL/sqwo/labels" \
    --out-dir "$FINAL/sqwo/policy/_smoke/$policy" --steps 200 --checkpoints 200 --no-resume
}

run_eval() {
  local task=$1 policy=$2 step=$3
  local -a seeds_arg=(--seeds)
  local command="eval_${policy}_${step}"
  for seed in $(seq 1000 1049); do seeds_arg+=("$seed"); done
  run_stage "eval-$task-$policy-$step" 0 "$SIM" "$SIM_SCRIPT" "$command" "$task" \
    "$EMB" "$LEARN" --grid 2 --graph-dir "$FINAL/$task/graph" \
    --policy-dir "$FINAL/$task/policy/$policy" \
    --eval-dir "$FINAL/$task/policy/$policy/eval_fix1/$step" --horizon 400 "${seeds_arg[@]}"
}

run_smoke_eval() {
  local policy=$1 command="eval_${1}_200"
  run_stage "smoke-eval-$policy" 0 "$SIM" "$SIM_SCRIPT" "$command" sqwo \
    "$EMB" "$LEARN" --grid 2 --graph-dir "$FINAL/sqwo/graph" \
    --policy-dir "$FINAL/sqwo/policy/_smoke/$policy" \
    --eval-dir "$FINAL/sqwo/policy/_smoke/$policy/eval/200" --horizon 400 --seeds 1000
}

run_smoke() {
  local smoke_ok=1
  for policy in final bc; do
    if ! run_smoke_train "$policy"; then smoke_ok=0; fi
  done
  if (( smoke_ok )); then
    for policy in final bc; do
      if ! run_smoke_eval "$policy"; then smoke_ok=0; fi
    done
  fi
  if (( smoke_ok )); then
    run_stage smoke-summary 0 "$SIM" "$HELPER" smoke-summary || smoke_ok=0
  fi
  (( smoke_ok ))
}

if [[ ${1:-} == --preflight-only ]]; then
  (( label_ok )) || exit 1
  run_tokens sqwo || exit 1
  run_smoke || exit 1
  exit 0
fi

if (( label_ok )); then
  if run_tokens sqwo; then
    smoke_ok=1
    if [[ -f "$FINAL/sqwo/policy/smoke_summary.json" ]]; then
      echo "sqwo smoke stage already completed; reuse"
    elif ! run_smoke; then
      smoke_ok=0
    fi
    if (( smoke_ok )); then
      run_train sqwo final || record_skip train-sqwo-final "see prior failure"
      run_train sqwo bc || record_skip train-sqwo-bc "see prior failure"
      for policy in final bc; do
        for step in 100000 75000 50000 25000; do
          if [[ -f "$FINAL/sqwo/policy/$policy/ema_$step.pt" && -f "$FINAL/sqwo/policy/$policy/norm.npz" ]]; then
            run_eval sqwo "$policy" "$step" || record_skip "eval-sqwo-$policy-$step" "stage failed twice"
          else
            record_skip "eval-sqwo-$policy-$step" "checkpoint or normalization missing"
          fi
        done
      done
    else
      record_skip sqwo-training "smoke verification did not pass"
    fi
  else
    record_skip sqwo-training "token stage failed twice"
  fi
else
  record_skip all-training "label check did not pass"
fi

if run_tokens sqwb; then
  run_train sqwb final || record_skip train-sqwb-final "see prior failure"
  run_train sqwb bc || record_skip train-sqwb-bc "see prior failure"
  for policy in final bc; do
    for step in 100000 75000 50000 25000; do
      if [[ -f "$FINAL/sqwb/policy/$policy/ema_$step.pt" && -f "$FINAL/sqwb/policy/$policy/norm.npz" ]]; then
        run_eval sqwb "$policy" "$step" || record_skip "eval-sqwb-$policy-$step" "stage failed twice"
      else
        record_skip "eval-sqwb-$policy-$step" "checkpoint or normalization missing"
      fi
    done
  done
else
  record_skip sqwb-training "token stage failed twice"
fi

run_stage report 0 "$SIM" "$ROOT/experiments/v21img_g2_train_report.py" || record_skip report "report generator failed twice"
if [[ -f "$ROOT/docs/reports/v2.1img_g2_train.md" ]]; then
  git -C "$ROOT" add docs/reports/v2.1img_g2_train.md
  if ! git -C "$ROOT" diff --cached --quiet; then
    git -C "$ROOT" commit -m "Report v2.1img-g2 policy training"
  fi
fi
