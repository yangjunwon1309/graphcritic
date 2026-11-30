#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
PY=$ROOT/.pixi/envs/bench/bin/python
DQC=$ROOT/third_party/dqc
RUN_STAGE=$ROOT/experiments/v21_run_stage.sh

if [[ $# != 1 ]]; then
  echo "usage: $0 {a0|can-bc|can-gsr|can-graph|square-bc|square-gsr|square-graph|summary|all}" >&2
  exit 2
fi
STAGE=$1

run_prep_task() {
  local task=$1
  local out=$ROOT/outputs/robomimic/${task}_mh/v21
  "$RUN_STAGE" "${task}-select" "$out" -- "$PY" "$ROOT/experiments/v21_gsr_composition.py" \
    --stage select --task "$task"
  "$RUN_STAGE" "${task}-dtheta" "$out" -- "$PY" "$ROOT/experiments/v21_gsr_composition.py" \
    --stage dtheta --task "$task"
  if ! grep -q '"passed": true' "$out/dtheta/summary.json"; then
    echo "$task d_theta gate failed; recording the remaining A0 graph gates. Training remains blocked." >&2
  fi
  if ! "$RUN_STAGE" "${task}-graph" "$out" -- "$PY" "$ROOT/experiments/v21_gsr_composition.py" \
      --stage graph --task "$task"; then
    echo "$task graph gate failed; preserving its gate report. Training remains blocked." >&2
  fi
}

require_all_a0_gates() {
  for task in can square; do
    local out=$ROOT/outputs/robomimic/${task}_mh/v21
    if ! grep -q '"passed": true' "$out/graph/gates.json"; then
      echo "$task A0 gates did not pass; actor training is stopped." >&2
      return 4
    fi
  done
}

run_train() {
  local task=$1 condition=$2
  local out=$ROOT/outputs/robomimic/${task}_mh/v21
  require_all_a0_gates

  local common=(
    --seed=0 --env_name="${task}-mh-low_dim" --task_mode=robomimic
    --robomimic_task="$task" --robomimic_dataset_type=mh
    --robomimic_dataset_path="$out/data/gsr_subset.hdf5"
    --robomimic_cache_dir="$out/data/cache" --robomimic_protocol=absorbing_goal
    --offline_steps=300000 --log_interval=5000 --eval_interval=50000
    --save_interval=50000 --eval_episodes=50 --video_episodes=0
    --report_success_episode_length_p50=True
    --agent="$DQC/agents/dqc.py" --agent.batch_size=256 --agent.lr=0.0003
    --agent.discount=0.995 --agent.policy_chunk_size=5 --agent.num_qs=2
    --agent.q_agg=mean --agent.best_of_n=32 --agent.flow_steps=10
    --agent.actor_hidden_dims=1024,1024,1024,1024 --agent.actor_layer_norm=True
    --agent.layer_norm=True
  )
  local task_out="$out/runs/$condition/seed0"
  local run_group="v21-${task}-$(printf '%s' "$condition" | tr '[:upper:]' '[:lower:]')-s0"

  case "$condition" in
    BC)
      "$RUN_STAGE" "${task}-BC" "$out" -- "$PY" "$DQC/main.py" \
        --run_group="$run_group" "${common[@]}" --save_dir="$task_out" \
        --best_of_n_eval_values=1 --critic_mode=bc \
        --agent.backup_horizon=25 --agent.use_chunk_critic=True \
        --agent.graph_target_level=chunk --agent.bc_weight_mode=none
      ;;
    GSR)
      "$RUN_STAGE" "${task}-GSR" "$out" -- "$PY" "$DQC/main.py" \
        --run_group="$run_group" "${common[@]}" --save_dir="$task_out" \
        --best_of_n_eval_values=1 --critic_mode=bc \
        --bc_weights="$out/graph/gsr_retrieval_weights.npy" \
        --agent.backup_horizon=25 --agent.use_chunk_critic=True \
        --agent.graph_target_level=chunk --agent.bc_weight_mode=external
      ;;
    GRAPH)
      "$RUN_STAGE" "${task}-GRAPH" "$out" -- "$PY" "$DQC/main.py" \
        --run_group="$run_group" "${common[@]}" --save_dir="$task_out" \
        --best_of_n_eval_values=1,32 --critic_mode=graph \
        --graph_targets="$out/graph/graph_targets.npz" \
        --bc_weights="$out/graph/graph_adv_weights.npy" \
        --agent.backup_horizon=5 --agent.use_chunk_critic=False \
        --agent.graph_target_level=action --agent.bc_weight_mode=graph_adv
      ;;
    *) echo "unknown condition: $condition" >&2; exit 2 ;;
  esac
}

case "$STAGE" in
  a0)
    run_prep_task can
    run_prep_task square
    require_all_a0_gates
    ;;
  can-bc) run_train can BC ;;
  can-gsr) run_train can GSR ;;
  can-graph) run_train can GRAPH ;;
  square-bc) run_train square BC ;;
  square-gsr) run_train square GSR ;;
  square-graph) run_train square GRAPH ;;
  summary)
    "$RUN_STAGE" summary "$ROOT/outputs/robomimic/v21" -- \
      "$PY" "$ROOT/experiments/v21_gsr_composition.py" --stage summarize
    ;;
  all)
    run_prep_task can
    run_prep_task square
    require_all_a0_gates
    run_train can BC
    run_train can GSR
    run_train can GRAPH
    run_train square BC
    run_train square GSR
    run_train square GRAPH
    "$RUN_STAGE" summary "$ROOT/outputs/robomimic/v21" -- \
      "$PY" "$ROOT/experiments/v21_gsr_composition.py" --stage summarize
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
