#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
OUT=$ROOT/outputs/robomimic/transport_mh/v21gf_tr2/mh300
LOG=$OUT/logs
mkdir -p "$LOG"

if [[ ${V21GF_TR2_SLEEP_HELD:-0} != 1 ]]; then
    rm -f "$LOG/sleep_inhibit_started"
    if command -v systemd-inhibit >/dev/null 2>&1; then
        set +e
        systemd-inhibit --what=sleep:idle --who=graphcritic --why=v2.1gf-tr2 --mode=block \
            env V21GF_TR2_SLEEP_HELD=1 V21GF_TR2_SLEEP_METHOD=systemd-inhibit "$0" "$@"
        status=$?
        set -e
        if [[ -f "$LOG/sleep_inhibit_started" ]]; then exit "$status"; fi
        printf '%s\n' 'systemd-inhibit failed before runner start' > "$LOG/inhibit_systemd_failure.txt"
    fi
    if command -v gnome-session-inhibit >/dev/null 2>&1; then
        set +e
        gnome-session-inhibit --inhibit suspend:idle --reason 'v2.1gf-tr2' \
            env V21GF_TR2_SLEEP_HELD=1 V21GF_TR2_SLEEP_METHOD=gnome-session-inhibit "$0" "$@"
        status=$?
        set -e
        if [[ -f "$LOG/sleep_inhibit_started" ]]; then exit "$status"; fi
        printf '%s\n' 'gnome-session-inhibit failed before runner start' > "$LOG/inhibit_gnome_failure.txt"
    fi
    export V21GF_TR2_SLEEP_HELD=failed
fi

if [[ ${V21GF_TR2_SLEEP_HELD:-0} == 1 ]]; then
    date --iso-8601=seconds > "$LOG/sleep_inhibit_started"
fi
if [[ ! -f "$LOG/pipeline_started_at" ]]; then
    if [[ ! -f "$LOG/sleep_inhibit_started" && -d "$OUT" ]]; then
        rm -rf -- "$OUT"
        mkdir -p "$LOG"
    fi
    date --iso-8601=seconds > "$LOG/pipeline_started_at"
fi
exec 8>"$LOG/pipeline.lock"
flock -n 8

run() {
    local stage=$1 mode=${2:-gpu}
    if [[ -f "$LOG/$stage.exit-code" && $(<"$LOG/$stage.exit-code") == 0 && -f "$LOG/$stage.result.json" ]]; then
        return
    fi
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$stage"
    experiments/v21gf_transport_tr2_run_stage.sh "$stage" "$mode"
}

run input cpu
run prepare cpu
run reuse cpu
run table_0 gpu
run regression cpu
run calibration gpu
run diagnostics gpu
run inverse_0 gpu
run p_0 gpu
run label_0 gpu
run flow_train_0 gpu
for step in 25000 50000 75000 100000; do run "flow_eval_0_$step"; done
for round in 1 2 3 4; do
    run "collect_$round"
    run "graph_$round" cpu
    run "table_$round"
    run "label_$round"
    run "flow_train_$round"
    run "inverse_$round"
    run "flow_eval_${round}_$((100000 + 20000 * round))"
    run "p_$round"
    run "compare_$round" cpu
done

started=$(<"$LOG/pipeline_started_at")
journalctl --user --since "$started" --no-pager -o short-iso > "$LOG/journal_user_since_start.txt" 2> "$LOG/journal_user_error.txt" || true
journalctl --since "$started" --no-pager -o short-iso > "$LOG/journal_system_since_start.txt" 2> "$LOG/journal_system_error.txt" || true
rg -i 'suspend|suspending|sleeping|entering sleep|systemd-sleep|resum' "$LOG/journal_user_since_start.txt" "$LOG/journal_system_since_start.txt" > "$LOG/suspend_events.txt" || true
"$ROOT/.pixi/envs/bench/bin/python" - "$LOG" "${V21GF_TR2_SLEEP_METHOD:-failed}" <<'PY'
import json, sys
from pathlib import Path
logs, method = Path(sys.argv[1]), sys.argv[2]
def read(name):
    path = logs / name
    return path.read_text(errors="replace") if path.exists() else ""
events = [x for x in read("suspend_events.txt").splitlines() if x.strip()]
result = {"method": method, "start": read("pipeline_started_at").strip(),
          "inhibitor_started": read("sleep_inhibit_started").strip() or None,
          "suspend_event_count": len(events), "suspend_events": events,
          "journal_user_error": read("journal_user_error.txt").strip() or None,
          "journal_system_error": read("journal_system_error.txt").strip() or None}
(logs / "sleep_inhibit.json").write_text(json.dumps(result, indent=2) + "\n")
PY
run report cpu
