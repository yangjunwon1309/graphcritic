#!/usr/bin/env bash
set -uo pipefail

ROOT="/home/yjw/graphcritic"
cd "$ROOT"
PY="$ROOT/.pixi/envs/bench/bin/python"
PROGRAM="$ROOT/experiments/v21gf_flowfix.py"
OUT="$ROOT/outputs/robomimic/v21gf_trf"
LOGS="$OUT/logs"
STAGES=(S0 F2_25000 F2_50000 F2_75000 F2_100000 S1 S2 F1_25000 F1_50000 F1_75000 F1_100000 F12_25000 F12_50000 F12_75000 F12_100000 report)

usage() {
  echo "usage: $0 [--dry-run | --stage NAME]"
}

if [[ "${1:-}" == "--dry-run" ]]; then
  [[ $# -eq 1 ]] || { usage >&2; exit 2; }
  exec "$PY" "$PROGRAM" --dry-run
fi

ONLY_STAGE=""
if [[ "${1:-}" == "--stage" ]]; then
  if [[ $# -ne 2 ]]; then usage >&2; exit 2; fi
  ONLY_STAGE="$2"
  found=0
  for stage in "${STAGES[@]}"; do [[ "$stage" == "$ONLY_STAGE" ]] && found=1; done
  [[ "$found" -eq 1 ]] || { usage >&2; exit 2; }
elif [[ $# -ne 0 ]]; then
  usage >&2
  exit 2
fi

mkdir -p "$LOGS"
echo "[RUN_BEGIN] $(date +%Y-%m-%dT%H:%M:%S%z)"

prerequisites() {
  case "$1" in
    S0) echo "" ;;
    F2_*|S1|report) echo "S0" ;;
    S2) echo "S1" ;;
    F1_*|F12_*) echo "S2" ;;
    *) return 2 ;;
  esac
}

result_ok() {
  local path="$LOGS/$1.result.json"
  [[ -f "$path" ]] || return 1
  "$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); raise SystemExit(0 if r.get("exit_code")==0 else 1)' "$path"
}

unique_stale_path() {
  local path="$1" stamp target suffix=0
  stamp=$(date +%Y%m%d%H%M%S)
  target="${path}.stale.${stamp}"
  while [[ -e "$target" || -L "$target" ]]; do
    suffix=$((suffix + 1))
    target="${path}.stale.${stamp}.${suffix}"
  done
  printf '%s' "$target"
}

invalidate_downstream() {
  local stage="$1" target path downstream
  local affected=()
  if [[ "$stage" == "S1" ]]; then
    affected=(S2 F1_25000 F1_50000 F1_75000 F1_100000 F12_25000 F12_50000 F12_75000 F12_100000)
  elif [[ "$stage" == "S2" ]]; then
    affected=(F1_25000 F1_50000 F1_75000 F1_100000 F12_25000 F12_50000 F12_75000 F12_100000)
  fi
  for downstream in "${affected[@]}"; do
    path="$LOGS/$downstream.result.json"
    if [[ -f "$path" ]]; then
      target=$(unique_stale_path "$path")
      mv "$path" "$target"
      echo "[$stage] invalidated $path -> $target"
    fi
  done
}

output_folder() {
  case "$1" in
    S1) echo "$OUT/transport_mh300/labels_short" ;;
    S2) echo "$OUT/transport_mh300/flow_short" ;;
    F2_*|F1_*|F12_*) echo "$OUT/transport_mh300/eval/$1" ;;
    *) echo "" ;;
  esac
}

run_one() {
  local stage="$1" prereq prereq_failed=0 output stale available memory_max workers gpu smi_path smi_rc
  local attempt=1 attempt_dir unit_name rc result_path required
  prereq=$(prerequisites "$stage") || return 2
  for required in $prereq; do
    if ! result_ok "$required"; then prereq_failed=1; fi
  done
  if [[ "$prereq_failed" -eq 1 ]]; then
    "$PY" "$PROGRAM" --record-skipped "$stage"
    echo "[$stage] skipped_prerequisite"
    return 0
  fi

  if "$PY" "$PROGRAM" --is-complete "$stage"; then
    echo "[$stage] already complete with current dependency hashes; skipped"
    return 0
  fi

  invalidate_downstream "$stage"
  output=$(output_folder "$stage")
  if [[ -n "$output" && ( -e "$output" || -L "$output" ) ]]; then
    stale=$(unique_stale_path "$output")
    mv "$output" "$stale"
    echo "[$stage] moved stale output $output -> $stale"
  fi

  available=$(awk '$1 == "MemAvailable:" { printf "%d", $2 * 1024; exit }' /proc/meminfo)
  if [[ -z "$available" || "$available" -le 0 ]]; then
    echo "[$stage] unable to read MemAvailable" >&2
    return 2
  fi
  memory_max=$(awk -v bytes="$available" 'BEGIN { printf "%d", bytes * 0.80 }')
  workers=$(awk -v cap="$memory_max" 'BEGIN { w=int(0.80 * cap / 1.2e9); if (w > 13) w=13; if (w < 1) w=1; print w }')
  gpu=0
  case "$stage" in S1|S2|F2_*|F1_*|F12_*) gpu=1 ;; esac
  smi_path="$LOGS/$stage.nvidia-smi.txt"
  if [[ "$gpu" -eq 1 ]]; then
    if nvidia-smi >"$smi_path" 2>&1; then smi_rc=0; else smi_rc=$?; fi
    printf '%s\n' "$smi_rc" > "$LOGS/$stage.nvidia-smi.rc"
  else
    rm -f "$smi_path" "$LOGS/$stage.nvidia-smi.rc"
  fi
  while [[ -d "$LOGS/$stage.attempt.$attempt" ]]; do attempt=$((attempt + 1)); done
  attempt_dir="$LOGS/$stage.attempt.$attempt"
  mkdir -p "$attempt_dir"
  unit_name="v21gf-trf-${stage,,}-${BASHPID}-$(date +%s)"
  echo "[$stage] MemoryMax=$memory_max bytes W=$workers GPU_requested=$gpu nvidia_smi_rc=${smi_rc:-not-run}"
  set +e
  systemd-run --user --scope --quiet --unit="$unit_name" --property="MemoryMax=$memory_max" \
    /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false \
    V21GF_TRF_MEMORY_MAX="$memory_max" V21GF_TRF_W="$workers" \
    "$PY" "$PROGRAM" "$stage" 2>&1 | tee "$attempt_dir/console.log"
  rc=${PIPESTATUS[0]}
  result_path="$LOGS/$stage.result.json"
  if [[ "$rc" -eq 0 ]]; then
    rm -rf "$attempt_dir"
    echo "[$stage] completed"
    return 0
  fi
  if [[ ! -f "$result_path" ]]; then
    "$PY" "$PROGRAM" --record-launch-failure "$stage" "$rc" "$memory_max" "$workers" \
      "$attempt_dir/console.log"
  fi
  echo "[$stage] failed with exit code $rc; retained $attempt_dir" >&2
  return "$rc"
}

if [[ -n "$ONLY_STAGE" ]]; then
  run_one "$ONLY_STAGE"
  exit $?
fi

failures=0
for stage in "${STAGES[@]}"; do
  run_one "$stage"
  rc=$?
  if [[ "$rc" -ne 0 ]]; then
    failures=1
    if [[ "$stage" == "S0" ]]; then
      echo "S0 input gate failed; stopping as specified" >&2
      exit "$rc"
    fi
  fi
done
exit "$failures"
