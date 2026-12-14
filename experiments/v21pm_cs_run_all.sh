#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/yjw/graphcritic
PY="$ROOT/.pixi/envs/bench/bin/python"
DRIVER="$ROOT/experiments/v21pm_cs.py"
BASE="$ROOT/outputs/robomimic/v21pm_cs"
cd "$ROOT"

FULL_E=0
if [[ "${1:-}" == "--full-e" ]]; then FULL_E=1; shift; fi
if [[ "$FULL_E" == "1" && "${1:-}" == "--dry-run" ]]; then
    exec "$PY" "$DRIVER" --dry-run-full-e
fi
if [[ "$FULL_E" == "0" && "${1:-}" == "--dry-run" ]]; then
    exec "$PY" "$DRIVER" --dry-run
fi
if (($#)); then
    echo "usage: $0 [--dry-run] [--full-e [--dry-run]]" >&2
    exit 2
fi

if [[ "$FULL_E" == "1" ]]; then
    mapfile -t STAGES < <("$PY" "$DRIVER" --list-full-e-stages)
else
    mapfile -t STAGES < <("$PY" "$DRIVER" --list-stages)
fi
for stage in "${STAGES[@]}"; do
    if "$PY" "$DRIVER" --is-completed "$stage"; then
        echo "$stage: 완료(건너뜀)"
        continue
    fi

    if [[ "$stage" == "CSF_report" ]]; then
        log_dir="$BASE/logs"
    elif [[ "$stage" == DSQ_* ]]; then
        log_dir="$BASE/sqwo_fullE/logs"
    elif [[ "$stage" == CSF_* ]]; then
        task="${stage#CSF_}"
        task="${task%%_*}"
        log_dir="$BASE/${task}_fullE/logs"
    else
        task="${stage#CS_}"
        task="${task%%_*}"
        log_dir="$BASE/$task/logs"
        [[ "$stage" == "CS_report" ]] && log_dir="$BASE/logs"
    fi
    mkdir -p "$log_dir"
    timestamp="$(date +%Y%m%d%H%M%S)"
    log="$log_dir/${stage}.attempt.${timestamp}.log"

    read -r _ available_kb < <(awk '/^MemAvailable:/ {print $1, $2}' /proc/meminfo)
    memory_max=$((available_kb * 1024 * 80 / 100))
    workers=1
    if [[ "$stage" == *_E_* || "$stage" == *_collect_* || "$stage" == DSQ_eval_old_* ]]; then workers=10; fi

    if [[ "$stage" != "CS_report" && "$stage" != "CSF_report" ]]; then
        {
            echo "[$stage] GPU preflight: nvidia-smi"
            nvidia-smi
            echo "[$stage] compute processes (must be empty):"
            nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
        } >"$log" 2>&1 || { echo "$stage: nvidia-smi failed; see $log" >&2; exit 76; }
        compute_apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
        if [[ -n "$compute_apps" ]]; then
            echo "$stage: GPU compute process present: $compute_apps" | tee -a "$log" >&2
            exit 77
        fi
    fi

    echo "$stage: MemoryMax=$memory_max W=$workers log=$log"
    set +e
    systemd-run --user --scope -p "MemoryMax=$memory_max" -- \
        /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false \
        V21PM_CS_MEMORY_MAX="$memory_max" V21PM_CS_WORKERS="$workers" \
        "$PY" "$DRIVER" "$stage" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    set -e
    if ((rc != 0)); then
        echo "$stage: exit=$rc; stopped so this stage can be resumed" >&2
        exit "$rc"
    fi
done
