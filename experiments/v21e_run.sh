#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
DQC=$ROOT/third_party/dqc
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21e_run_stage.sh
PROTOCOL=$ROOT/experiments/v21e_checkpoint_protocol.py
OUT=$ROOT/outputs/robomimic/v21e

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate|can-bc|can-graph|square-bc|square-graph|final-can|final-square|summary}" >&2
  exit 2
fi
STAGE=$1

require_gate() {
  [[ -f $OUT/gates.json ]] || { echo "v2.1e gates are missing" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$OUT/gates.json"
}

run_gate() {
  "$DRIVER" gate "$OUT" -- "$PY" "$PROTOCOL" gate --output "$OUT"
  require_gate
}

run_train() {
  local task=$1 run=$2
  require_gate
  local subset=$ROOT/outputs/robomimic/${task}_mh/v21/data/gsr_subset.hdf5
  local cache=$ROOT/outputs/robomimic/${task}_mh/v21e/data/cache
  local task_out=$ROOT/outputs/robomimic/${task}_mh/v21e/runs/${run}/seed0
  local run_group="v21e-${task}-${run,,}-s0"
  local graph_args=()
  local critic_mode=bc
  local weight_mode=none
  local best_eval=1
  local backup_horizon=16
  local use_chunk=true
  local graph_target_level=chunk
  if [[ $run == GRAPH ]]; then
    critic_mode=graph
    weight_mode=gsr
    backup_horizon=5
    use_chunk=false
    graph_target_level=action
    graph_args+=(--graph_targets="$ROOT/outputs/robomimic/${task}_mh/v21b/graph/graph_targets.npz")
  fi
  local gpu_processes
  mkdir -p "$OUT/logs"
  gpu_processes=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv)
  printf '%s\n' "$gpu_processes" > "$OUT/logs/${task}-${run,,}.gpu-before.csv"
  printf '%s\n' "$gpu_processes"
  if [[ $(printf '%s\n' "$gpu_processes" | tail -n +2 | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
    echo "GPU compute process detected; refusing to start ${task} ${run}" >&2
    return 5
  fi
  "$DRIVER" "${task}-${run,,}" "$OUT" -- \
    "$PY" "$DQC/main.py" --run_group="$run_group" \
    --seed=0 --env_name="${task}-mh-low_dim" --task_mode=robomimic \
    --robomimic_task="$task" --robomimic_dataset_type=mh \
    --robomimic_dataset_path="$subset" --robomimic_cache_dir="$cache" \
    --robomimic_protocol=absorbing_goal \
    --offline_steps=300000 --log_interval=5000 --eval_interval=50000 \
    --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
    --report_success_episode_length_p50=True \
    --agent="$DQC/agents/dqc.py" --agent.actor_type=adaln_zero \
    --agent.actor_pred_horizon=16 --agent.policy_chunk_size=5 \
    --agent.backup_horizon="$backup_horizon" --agent.use_chunk_critic="$use_chunk" \
    --agent.graph_target_level="$graph_target_level" \
    --agent.actor_hidden_dims=512,512,512,512 --agent.actor_layer_norm=True \
    --agent.batch_size=256 --agent.lr=0.0003 \
    --agent.actor_lr_schedule=warmup_cosine_500_300000 \
    --agent.discount=0.995 --agent.flow_steps=10 \
    --agent.best_of_n=32 --agent.bc_weight_mode="$weight_mode" \
    --best_of_n_eval_values="$best_eval" --critic_mode="$critic_mode" \
    "${graph_args[@]}" --save_dir="$task_out"
}

run_final() {
  require_gate
  "$DRIVER" "final-${STAGE#final-}" "$OUT" -- \
    "$PY" "$PROTOCOL" "$STAGE" --output "$OUT"
}

case "$STAGE" in
  gate) run_gate ;;
  can-bc) run_train can BC ;;
  can-graph) run_train can GRAPH ;;
  square-bc) run_train square BC ;;
  square-graph) run_train square GRAPH ;;
  final-can|final-square) run_final ;;
  summary)
    require_gate
    "$DRIVER" summary "$OUT" -- "$PY" "$PROTOCOL" summary --output "$OUT"
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
