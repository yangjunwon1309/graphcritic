#!/usr/bin/env bash
set -uo pipefail

ROOT=/home/yjw/graphcritic
PY="$ROOT/.pixi/envs/bench/bin/python"
DRIVER="$ROOT/experiments/v21gf_tro.py"
LOGS="$ROOT/outputs/robomimic/v21gf_tro/logs"
cd "$ROOT" || exit 2

if [[ $# -gt 0 && "$1" == "--dry-run" && $# -eq 1 ]]; then
  exec "$PY" "$DRIVER" --dry-run
fi

single_stage=""
if [[ $# -gt 0 ]]; then
  if [[ $# -eq 2 && "$1" == "--stage" ]]; then
    single_stage="$2"
  else
    echo "usage: v21gf_tro_run_all.sh [--dry-run | --stage NAME]" >&2
    exit 2
  fi
fi

stages=(S0 LR0 E0
  collect_1 graph_1 table_1 label_1 flow_train_1 inverse_1 E1 compare_1
  collect_2 graph_2 table_2 label_2 flow_train_2 inverse_2 E2 compare_2
  collect_3 graph_3 table_3 label_3 flow_train_3 inverse_3 E3 compare_3
  collect_4 graph_4 table_4 label_4 flow_train_4 inverse_4 E4 compare_4
  report)
if [[ -n "$single_stage" ]]; then
  stages=("$single_stage")
fi

mkdir -p "$LOGS"
exec 9>"$LOGS/pipeline.lock"
if ! flock -n 9; then
  echo "이미 실행 중" >&2
  exit 4
fi

overall_rc=0
for stage in "${stages[@]}"; do
  prereq_json=$("$PY" "$DRIVER" --prerequisites "$stage") || exit 2
  missing_count=$("$PY" -c 'import json,sys; print(len(json.loads(sys.argv[1])))' "$prereq_json") || exit 2
  if (( missing_count > 0 )); then
    "$PY" "$DRIVER" --record-skipped "$stage" || overall_rc=1
    echo "[$stage] skipped_prerequisite: $prereq_json"
    overall_rc=1
    if [[ "$stage" == "S0" ]]; then exit 1; fi
    continue
  fi

  prepare_json=$("$PY" "$DRIVER" --prepare "$stage") || exit 2
  action=$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["action"])' "$prepare_json") || exit 2
  if [[ "$action" == "skip_complete" ]]; then
    echo "[$stage] skipped_complete"
    check_count=$("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(len(r.get("failed_checks",[])))' \
      "$LOGS/$stage.result.json") || check_count=1
    (( check_count == 0 )) || overall_rc=1
    continue
  fi

  mem_kb=$(awk '$1 == "MemAvailable:" { print $2; exit }' /proc/meminfo)
  if [[ -z "$mem_kb" ]]; then
    echo "[$stage] MemAvailable unavailable" >&2
    exit 1
  fi
  memory_max=$(( mem_kb * 1024 * 80 / 100 ))
  workers=1
  if [[ "$stage" == collect_* || "$stage" =~ ^E[0-4]$ ]]; then
    workers=$(( (memory_max * 4 / 5) / 1200000000 ))
    (( workers < 1 )) && workers=1
    (( workers > 13 )) && workers=13
  fi
  printf '[%s] MemoryMax=%s W=%s\n' "$stage" "$memory_max" "$workers"

  if [[ "$stage" == LR0 || "$stage" == E[0-4] || "$stage" == collect_* ||
        "$stage" == table_* || "$stage" == label_* || "$stage" == flow_train_* ||
        "$stage" == inverse_* ]]; then
    set +e
    nvidia-smi >"$LOGS/$stage.nvidia-smi.txt" 2>&1
    smi_rc=$?
    set -e
    printf '%s\n' "$smi_rc" >"$LOGS/$stage.nvidia-smi.rc"
  fi

  attempt=1
  while [[ -e "$LOGS/$stage.attempt.$attempt" ]]; do ((attempt+=1)); done
  attempt_dir="$LOGS/$stage.attempt.$attempt"
  mkdir -p "$attempt_dir"
  console="$attempt_dir/console.log"
  set +e
  systemd-run --user --scope -p "MemoryMax=$memory_max" -- \
    /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false \
    V21GF_TRO_MEMORY_MAX="$memory_max" V21GF_WORKERS="$workers" \
    "$PY" "$DRIVER" "$stage" 2>&1 | tee "$console"
  stage_rc=${PIPESTATUS[0]}
  set -e
  if [[ ! -s "$LOGS/$stage.result.json" ]]; then
    "$PY" "$DRIVER" --record-launch-failure "$stage" "$stage_rc" "$memory_max" "$workers" "$console"
  fi
  echo "[$stage] stage_exit=$stage_rc"
  (( stage_rc == 0 )) || overall_rc=1
  check_count=$("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(len(r.get("failed_checks",[])))' \
    "$LOGS/$stage.result.json") || check_count=1
  (( check_count == 0 )) || overall_rc=1
  if [[ "$stage" == "S0" && "$stage_rc" -ne 0 ]]; then exit 1; fi
done
exit "$overall_rc"
