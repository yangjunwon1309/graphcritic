#!/usr/bin/env bash
set -uo pipefail

ROOT="/home/yjw/graphcritic"
cd "$ROOT"
PY="$ROOT/.pixi/envs/bench/bin/python"
LOGS="$ROOT/outputs/robomimic/v21gf_trh/logs"
STAGES=(S0 A_25000 A_50000 A_75000 A_100000 S1 S2 B_TP B_CP S3 B_TF_25000 B_TF_50000 B_TF_75000 B_TF_100000 report)

if [[ "${1:-}" == "--dry-run" ]]; then
  exec "$PY" -m experiments.v21gf_horizon --dry-run
fi

ONLY_STAGE=""
if [[ "${1:-}" == "--stage" ]]; then
  if [[ $# -ne 2 ]]; then
    echo "usage: $0 [--dry-run | --stage NAME]" >&2
    exit 2
  fi
  ONLY_STAGE="$2"
elif [[ $# -ne 0 ]]; then
  echo "usage: $0 [--dry-run | --stage NAME]" >&2
  exit 2
fi

mkdir -p "$LOGS"

run_one() {
  local stage="$1"
  local result="$LOGS/$stage.result.json"
  if [[ -f "$result" ]] && rg -q '"exit_code"[[:space:]]*:[[:space:]]*0' "$result"; then
    echo "[$stage] already complete; skipped"
    return 0
  fi

  local available limit workers gpu smi_path smi_rc attempt=1 attempt_dir unit_name rc
  available=$(awk '$1 == "MemAvailable:" { printf "%.0f", $2 * 1024; exit }' /proc/meminfo)
  if [[ -z "$available" || "$available" -le 0 ]]; then
    echo "[$stage] unable to read MemAvailable" >&2
    return 2
  fi
  limit=$(awk -v bytes="$available" 'BEGIN { printf "%.0f", bytes * 0.80 }')
  workers=$(awk -v cap="$limit" 'BEGIN { w=int(0.80 * cap / 1.2e9); if (w > 13) w=13; if (w < 1) w=1; print w }')
  gpu=1
  [[ "$stage" == "report" ]] && gpu=0
  smi_path="$LOGS/$stage.nvidia-smi.txt"
  smi_rc=""
  if [[ "$gpu" == "1" ]]; then
    if nvidia-smi >"$smi_path" 2>&1; then smi_rc=0; else smi_rc=$?; fi
  else
    rm -f "$smi_path"
  fi
  while [[ -d "$LOGS/$stage.attempt.$attempt" ]]; do attempt=$((attempt + 1)); done
  attempt_dir="$LOGS/$stage.attempt.$attempt"
  mkdir -p "$attempt_dir"
  unit_name="v21gf-trh-${stage,,}-${BASHPID}-$(date +%s)"
  export V21GF_TRH_MEMORY_MAX="$limit"
  export V21GF_TRH_W="$workers"
  export V21GF_TRH_GPU="$gpu"
  export V21GF_TRH_NVIDIA_SMI_PATH="$([[ "$gpu" == "1" ]] && echo "$smi_path" || true)"
  export V21GF_TRH_NVIDIA_SMI_RC="$smi_rc"

  echo "[$stage] MemoryMax=$limit bytes W=$workers GPU_requested=$gpu nvidia_smi_rc=${smi_rc:-not-run}"
  set +e
  systemd-run --user --scope --quiet --unit="$unit_name" --property="MemoryMax=$limit" \
    /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false \
    V21GF_TRH_MEMORY_MAX="$limit" V21GF_TRH_W="$workers" V21GF_TRH_GPU="$gpu" \
    V21GF_TRH_NVIDIA_SMI_PATH="${V21GF_TRH_NVIDIA_SMI_PATH}" \
    V21GF_TRH_NVIDIA_SMI_RC="${V21GF_TRH_NVIDIA_SMI_RC}" \
    "$PY" -m experiments.v21gf_horizon "$stage" 2>&1 | tee "$attempt_dir/console.log"
  rc=${PIPESTATUS[0]}
  if [[ "$rc" -eq 0 ]]; then
    rm -rf "$attempt_dir"
    echo "[$stage] complete"
    return 0
  fi
  printf '{"stage":"%s","exit_code":%s,"memory_max_bytes":%s,"W":%s,"console_log":"%s"}\n' \
    "$stage" "$rc" "$limit" "$workers" "$attempt_dir/console.log" > "$attempt_dir/attempt.json"
  env XLA_PYTHON_CLIENT_PREALLOCATE=false V21GF_TRH_MEMORY_MAX="$limit" \
    V21GF_TRH_W="$workers" V21GF_TRH_GPU="$gpu" \
    V21GF_TRH_NVIDIA_SMI_PATH="${V21GF_TRH_NVIDIA_SMI_PATH}" \
    V21GF_TRH_NVIDIA_SMI_RC="${V21GF_TRH_NVIDIA_SMI_RC}" \
    "$PY" -m experiments.v21gf_horizon --record-failure --stage "$stage" --exit-code "$rc"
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
