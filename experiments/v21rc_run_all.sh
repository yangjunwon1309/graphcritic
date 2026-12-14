#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.pixi/envs/bench/bin/python"
DRIVER="$ROOT/experiments/v21rc.py"
OUT="$ROOT/outputs/robomimic/v21rc"
cd "$ROOT"

usage() {
  echo "usage: $0 [--dry-run | gate | smoke | eval TASK VARIANT STEP SEEDSET | all | summary]" >&2
}

if [[ "${1:-}" == "--dry-run" ]]; then
  "$PY" "$DRIVER" list-stages
  exit 0
fi

ensure_clean() {
  local repo status
  for repo in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    status="$(git -C "$repo" status --porcelain --untracked-files=all)"
    if [[ -n "$status" ]]; then
      echo "dirty worktree; stage stopped: $repo" >&2
      printf '%s\n' "$status" >&2
      return 1
    fi
  done
}

run_stage() {
  local stage="$1"; shift
  local log="$OUT/logs/${stage}.log"
  local gpu_log="$OUT/logs/${stage}.nvidia-smi.txt"
  mkdir -p "$OUT/logs" "$(dirname "$log")"
  ensure_clean
  {
    printf 'stage=%s\n' "$stage"
    for repo in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
      printf 'repo=%s branch=%s head=%s clean=true\n' "$repo" \
        "$(git -C "$repo" branch --show-current)" "$(git -C "$repo" rev-parse HEAD)"
    done
  } > "$log"

  if ! nvidia-smi > "$gpu_log" 2>&1; then
    cat "$gpu_log" >> "$log"
    echo "nvidia-smi failed; see $gpu_log" >&2
    return 76
  fi
  if ! nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader >> "$gpu_log" 2>&1; then
    cat "$gpu_log" >> "$log"
    echo "nvidia-smi compute query failed; see $gpu_log" >&2
    return 76
  fi
  compute_apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
  if [[ -n "$compute_apps" ]]; then
    printf 'GPU compute processes are present:\n%s\n' "$compute_apps" | tee -a "$log" >&2
    return 77
  fi

  local available_bytes memory_max limit
  available_bytes="$(awk '/^MemAvailable:/ {print $2 * 1024}' /proc/meminfo)"
  memory_max=$((available_bytes * 40 / 100))
  limit=$((12 * 1024 * 1024 * 1024))
  if ((memory_max > limit)); then memory_max=$limit; fi
  printf 'MemoryMax_bytes=%s\nWorkers=%s\n' "$memory_max" 6 >> "$log"
  set +e
  systemd-run --user --scope -p "MemoryMax=$memory_max" -- \
    /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false MALLOC_ARENA_MAX=1 V21RC_MEMORY_MAX="$memory_max" \
    "$PY" "$DRIVER" "$@" >> "$log" 2>&1
  local rc=$?
  set -e
  printf 'exit_code=%s\n' "$rc" >> "$log"
  echo "$stage exit=$rc log=$log"
  return "$rc"
}

run_eval() {
  local task="$1" variant="$2" step="$3" seed_name="$4"
  if "$PY" "$DRIVER" is-completed "$task" "$variant" "$step" "$seed_name"; then
    echo "$task $variant $step $seed_name: complete; skip"
    return 0
  fi
  run_stage "${task}_${variant}_${step}_${seed_name}" eval "$task" "$variant" "$step" "$seed_name"
}

run_smokes() {
  for task in canwo canwb sqwo sqwb; do
    run_stage "smoke_${task}" smoke "$task"
  done
}

run_all_evaluations() {
  for task in canwo canwb sqwo sqwb; do
    for variant in base rec; do
      for step in 100000 150000 200000 250000 300000; do
        for seed_name in s0 s1; do
          run_eval "$task" "$variant" "$step" "$seed_name"
        done
      done
    done
  done
}

case "${1:-all}" in
  gate)
    run_stage gate gate
    ;;
  smoke)
    if (($# == 2)); then
      run_stage "smoke_$2" smoke "$2"
    elif (($# == 1)); then
      run_smokes
    else
      usage; exit 2
    fi
    ;;
  eval)
    shift
    if (($# != 4)); then usage; exit 2; fi
    run_eval "$1" "$2" "$3" "$4"
    ;;
  summary)
    run_stage summary summary
    ;;
  all)
    run_stage gate gate
    run_smokes
    run_all_evaluations
    run_stage summary summary
    ;;
  *)
    usage
    exit 2
    ;;
esac
