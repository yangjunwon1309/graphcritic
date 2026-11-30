#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DQC=$ROOT/third_party/dqc
DRIVER=$ROOT/experiments/v21d_run_stage.sh
GATES=$ROOT/experiments/v21d_gates.py
FLOW=$ROOT/experiments/v21d_flow_loss.py
OUT=$ROOT/outputs/robomimic/v21d

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate|can-bc|square-bc|flow-can|flow-square}" >&2
  exit 2
fi
STAGE=$1

require_gate() {
  [[ -f $OUT/gates.json ]] || { echo "v2.1d gates are missing" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$OUT/gates.json"
}

run_gate() {
  "$DRIVER" gate "$OUT" -- "$PY" "$GATES" --output "$OUT"
  require_gate
}

run_train() {
  local task=$1 subset=$ROOT/outputs/robomimic/${1}_mh/v21/data/gsr_subset.hdf5
  require_gate
  local task_out=$ROOT/outputs/robomimic/${task}_mh/v21d/runs/BC_AdaLN_W512/seed0
  local run_group="v21d-${task}-bc-adaln-w512-s0"
  local gpu_processes
  mkdir -p "$OUT/logs"
  gpu_processes=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv)
  printf '%s\n' "$gpu_processes" > "$OUT/logs/${task}-bc.gpu-before.csv"
  printf '%s\n' "$gpu_processes"
  if [[ $(printf '%s\n' "$gpu_processes" | tail -n +2 | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
    echo "GPU compute process detected; refusing to start ${task} training" >&2
    return 5
  fi
  "$DRIVER" "${task}-bc" "$OUT" -- \
    "$PY" "$DQC/main.py" --run_group="$run_group" \
    --seed=0 --env_name="${task}-mh-low_dim" --task_mode=robomimic \
    --robomimic_task="$task" --robomimic_dataset_type=mh \
    --robomimic_dataset_path="$subset" \
    --robomimic_cache_dir="$ROOT/outputs/robomimic/${task}_mh/v21d/data/cache" \
    --robomimic_protocol=absorbing_goal \
    --offline_steps=300000 --log_interval=5000 --eval_interval=50000 \
    --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
    --report_success_episode_length_p50=True \
    --agent="$DQC/agents/dqc.py" --agent.actor_type=adaln_zero \
    --agent.actor_pred_horizon=16 --agent.policy_chunk_size=5 --agent.backup_horizon=16 \
    --agent.actor_hidden_dims=512,512,512,512 --agent.actor_layer_norm=True \
    --agent.batch_size=256 --agent.lr=0.0003 --agent.discount=0.995 \
    --agent.flow_steps=10 --agent.best_of_n=1 --agent.bc_weight_mode=none \
    --critic_mode=bc --best_of_n_eval_values=1 --save_dir="$task_out"
}

run_flow() {
  local task=$1
  require_gate
  "$DRIVER" "flow-${task}" "$OUT" -- \
    "$PY" "$FLOW" --task "$task" --output "$OUT"
}

case "$STAGE" in
  gate) run_gate ;;
  can-bc) run_train can ;;
  square-bc) run_train square ;;
  flow-can) run_flow can ;;
  flow-square) run_flow square ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
