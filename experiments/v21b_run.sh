#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
PY=$ROOT/.pixi/envs/bench/bin/python
DQC=$ROOT/third_party/dqc
DRIVER=$ROOT/experiments/v21b_run_stage.sh
SCRIPT=$ROOT/experiments/v21b_local_rate_graph.py

if [[ $# != 1 ]]; then
  echo "usage: $0 {a0|can-bc|can-gsr|can-graph|square-bc|square-gsr|square-graph|summary|all}" >&2
  exit 2
fi
STAGE=$1

run_audit_graph() {
  local task=$1 out=$ROOT/outputs/robomimic/${1}_mh/v21b rc=0
  "$DRIVER" "${task}-audit" "$out" -- "$PY" "$SCRIPT" --stage audit --task "$task" || rc=$?
  if (( rc == 0 )); then
    rc=0
    "$DRIVER" "${task}-graph" "$out" -- "$PY" "$SCRIPT" --stage graph --task "$task" || rc=$?
  fi
  return "$rc"
}

require_graph_gates() {
  local task out
  for task in can square; do
    out=$ROOT/outputs/robomimic/${task}_mh/v21b/graph/gates.json
    if [[ ! -f $out ]] || ! grep -q '"passed": true' "$out"; then
      echo "$task v2.1b hard graph gate failed; actor training is stopped." >&2
      return 4
    fi
  done
}

run_a0() {
  local rc=0
  run_audit_graph can || rc=$?
  local square_rc=0
  run_audit_graph square || square_rc=$?
  (( rc == 0 )) || return "$rc"
  (( square_rc == 0 )) || return "$square_rc"
  require_graph_gates
}

run_train() {
  local task=$1 condition=$2 out=$ROOT/outputs/robomimic/${1}_mh/v21b
  require_graph_gates
  local common=(
    --seed=0 --env_name="${task}-mh-low_dim" --task_mode=robomimic
    --robomimic_task="$task" --robomimic_dataset_type=mh
    --robomimic_dataset_path="$ROOT/outputs/robomimic/${task}_mh/v21/data/gsr_subset.hdf5"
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
  local run_group="v21b-${task}-$(printf '%s' "$condition" | tr '[:upper:]' '[:lower:]')-s0"
  case "$condition" in
    BC)
      "$DRIVER" "${task}-BC" "$out" -- "$PY" "$DQC/main.py" --run_group="$run_group" \
        "${common[@]}" --save_dir="$task_out" --best_of_n_eval_values=1 --critic_mode=bc \
        --agent.backup_horizon=25 --agent.use_chunk_critic=True --agent.graph_target_level=chunk \
        --agent.bc_weight_mode=none
      ;;
    GSR)
      "$DRIVER" "${task}-GSR" "$out" -- "$PY" "$DQC/main.py" --run_group="$run_group" \
        "${common[@]}" --save_dir="$task_out" --best_of_n_eval_values=1 --critic_mode=bc \
        --bc_weights="$out/graph/gsr_retrieval_weights.npy" --agent.backup_horizon=25 \
        --agent.use_chunk_critic=True --agent.graph_target_level=chunk --agent.bc_weight_mode=external
      ;;
    GRAPH)
      "$DRIVER" "${task}-GRAPH" "$out" -- "$PY" "$DQC/main.py" --run_group="$run_group" \
        "${common[@]}" --save_dir="$task_out" --best_of_n_eval_values=1,32 --critic_mode=graph \
        --graph_targets="$out/graph/graph_targets.npz" --bc_weights="$out/graph/graph_adv_weights.npy" \
        --agent.backup_horizon=5 --agent.use_chunk_critic=False --agent.graph_target_level=action \
        --agent.bc_weight_mode=graph_adv
      ;;
    *) echo "unknown condition: $condition" >&2; exit 2 ;;
  esac
}

run_summary() {
  local out=$ROOT/outputs/robomimic/v21b
  "$DRIVER" summary "$out" -- "$PY" "$SCRIPT" --stage summarize
}

case "$STAGE" in
  a0) run_a0 ;;
  can-bc) run_train can BC ;;
  can-gsr) run_train can GSR ;;
  can-graph) run_train can GRAPH ;;
  square-bc) run_train square BC ;;
  square-gsr) run_train square GSR ;;
  square-graph) run_train square GRAPH ;;
  summary) run_summary ;;
  all)
    run_a0
    run_train can BC
    run_train can GSR
    run_train can GRAPH
    run_train square BC
    run_train square GSR
    run_train square GRAPH
    run_summary
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
