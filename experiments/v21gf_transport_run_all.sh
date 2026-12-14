#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
OUT=$ROOT/outputs/robomimic/transport_mh/v21gf_tr/mh300
LOG=$OUT/logs
mkdir -p "$LOG"
exec 8>"$LOG/pipeline.lock"
flock -n 8

run() {
    local stage=$1 mode=${2:-gpu}
    if [[ -f "$LOG/$stage.exit-code" && $(<"$LOG/$stage.exit-code") == 0 && -f "$LOG/$stage.result.json" ]]; then
        return
    fi
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$stage"
    experiments/v21gf_transport_run_stage.sh "$stage" "$mode"
}
run coordinates cpu
run states cpu
run offline_graph cpu
run calibration
run table_0
run inverse_0
run p_0
run label_0
run flow_train_0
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
run report cpu
