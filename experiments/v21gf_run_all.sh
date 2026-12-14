#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
log=outputs/robomimic/square_mh/v21gf/logs
run() {
    local stage=$1
    if [[ -f "$log/$stage.exit-code" && $(<"$log/$stage.exit-code") == 0 && "$stage" != report ]]; then
        return
    fi
    printf 'Starting %s\n' "$stage"
    ./experiments/v21gf_run_stage.sh "$@"
    printf 'Finished %s\n' "$stage"
}
run gate cpu
run s1 cpu
run inverse_0 gpu
run eval_0_planner gpu
run label_0 cpu
run flow_0 gpu
for step in 25000 50000 75000 100000; do
    for n in 1 32; do run "eval_0_${n}_${step}" gpu; done
done
for round in 1 2 3 4; do
    run "collect_$round" gpu
    run "graph_$round" cpu
    run "label_$round" cpu
    run "flow_$round" gpu
    run "inverse_$round" gpu
    step=$((100000 + round * 20000))
    for n in 1 32; do run "eval_${round}_${n}_${step}" gpu; done
done
run eval_4_planner gpu
run report cpu
