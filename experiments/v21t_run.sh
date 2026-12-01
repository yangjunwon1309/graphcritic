#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DQC=$ROOT/third_party/dqc
STAGE_DRIVER=$ROOT/experiments/v21e_run_stage.sh
TASK_SCRIPT=$ROOT/experiments/v21t_task_prep.py
OUT=$ROOT/outputs/robomimic/v21t

if [[ $# != 1 ]]; then
  echo "usage: $0 {d1|g0|g1|b0|eda-transport-mh|eda-transport-ph|eda-tool-hang-ph|b1-train|b2-train|train-transport|train-toolhang|b1-final|b2-final|summary}" >&2
  exit 2
fi
STAGE=$1

pass_json() {
  local path=$1
  [[ -f $path ]] || { echo "required gate is missing: $path" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$path"
}

require_b0_gate() {
  pass_json "$OUT/b0.json"
}

require_dataset_ready() {
  local dataset=$1
  require_b0_gate
  "$PY" -c 'import json,sys; g=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); n=sys.argv[3]; probes=b.get("actor_probes",{}); task_probe="tool_hang_ph" if n == "tool_hang_ph" else next((x for x in ("transport_mh","transport_ph") if x in probes), None); raise SystemExit(0 if g.get("datasets",{}).get(n,{}).get("passed") and task_probe in probes and b.get("passed") else 4)' \
    "$OUT/g1.json" "$OUT/b0.json" "$dataset"
}

run_task_stage() {
  local stage=$1
  shift
  "$STAGE_DRIVER" "$stage" "$OUT" -- "$PY" "$TASK_SCRIPT" "$@"
}

gpu_gate() {
  mkdir -p "$OUT/logs"
  local name=$1 gpu_processes
  gpu_processes=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv)
  printf '%s\n' "$gpu_processes" > "$OUT/logs/${name}.gpu-before.csv"
  printf '%s\n' "$gpu_processes"
  if [[ $(printf '%s\n' "$gpu_processes" | tail -n +2 | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
    echo "GPU compute process detected; refusing to start $name" >&2
    return 5
  fi
}

run_train() {
  local task=$1 dataset_type=$2 task_dir=$3
  require_dataset_ready "$task_dir"
  local data_path=$HOME/.robomimic/$task/$dataset_type/low_dim_v15.hdf5
  local cache=$ROOT/outputs/robomimic/$task_dir/v21t/cache
  local save_dir=$ROOT/outputs/robomimic/$task_dir/v21t/runs/BC/seed0
  local stage_name=${task_dir}-bc
  gpu_gate "$stage_name"
  "$STAGE_DRIVER" "$stage_name" "$OUT" -- \
    "$PY" "$DQC/main.py" --run_group="v21t-${task}-${dataset_type}-bc-s0" \
    --seed=0 --env_name="${task}-${dataset_type}-low_dim" --task_mode=robomimic \
    --robomimic_task="$task" --robomimic_dataset_type="$dataset_type" \
    --robomimic_dataset_path="$data_path" --robomimic_cache_dir="$cache" \
    --robomimic_protocol=absorbing_goal --offline_steps=300000 --log_interval=5000 \
    --eval_interval=50000 --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
    --report_success_episode_length_p50=True --agent="$DQC/agents/dqc.py" \
    --agent.actor_type=adaln_zero --agent.actor_pred_horizon=16 --agent.policy_chunk_size=5 \
    --agent.backup_horizon=16 --agent.use_chunk_critic=True \
    --agent.graph_target_level=chunk --agent.actor_hidden_dims=512,512,512,512 \
    --agent.actor_layer_norm=True --agent.batch_size=256 --agent.lr=0.0003 \
    --agent.actor_lr_schedule=warmup_cosine_500_300000 --agent.discount=0.995 \
    --agent.flow_steps=10 --agent.best_of_n=1 --agent.bc_weight_mode=none \
    --best_of_n_eval_values=1 --critic_mode=bc --save_dir="$save_dir"
}

run_train_only() {
  local task=$1 dataset_type=$2 task_dir=$3 stage_name=$4
  require_dataset_ready "$task_dir"
  local data_path=$HOME/.robomimic/$task/$dataset_type/low_dim_v15.hdf5
  local cache=$ROOT/outputs/robomimic/$task_dir/v21t/cache
  local save_dir=$ROOT/outputs/robomimic/$task_dir/v21t/runs/BC_train_only/seed0
  local run_group="v21t-${task}-${dataset_type}-bc-train-only-s0"
  gpu_gate "$stage_name"
  "$STAGE_DRIVER" "$stage_name" "$OUT" -- \
    "$PY" "$DQC/main.py" --run_group="$run_group" \
    --seed=0 --env_name="${task}-${dataset_type}-low_dim" --task_mode=robomimic \
    --robomimic_task="$task" --robomimic_dataset_type="$dataset_type" \
    --robomimic_dataset_path="$data_path" --robomimic_cache_dir="$cache" \
    --robomimic_protocol=absorbing_goal --offline_steps=300000 --log_interval=5000 \
    --eval_interval=0 --save_interval=50000 --eval_episodes=0 --video_episodes=0 \
    --report_success_episode_length_p50=False --agent="$DQC/agents/dqc.py" \
    --agent.actor_type=adaln_zero --agent.actor_pred_horizon=16 --agent.policy_chunk_size=5 \
    --agent.backup_horizon=16 --agent.use_chunk_critic=True \
    --agent.graph_target_level=chunk --agent.actor_hidden_dims=512,512,512,512 \
    --agent.actor_layer_norm=True --agent.batch_size=256 --agent.lr=0.0003 \
    --agent.actor_lr_schedule=warmup_cosine_500_300000 --agent.discount=0.995 \
    --agent.flow_steps=10 --agent.best_of_n=1 --agent.bc_weight_mode=none \
    --best_of_n_eval_values=1 --critic_mode=bc --save_dir="$save_dir"
}

case "$STAGE" in
  d1) run_task_stage d1-manifest d1 ;;
  g0) run_task_stage g0 g0 ;;
  g1)
    pass_json "$OUT/g0.json"
    run_task_stage g1-revision1 g1
    ;;
  b0)
    "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed_any_dataset") else 4)' "$OUT/g1.json"
    run_task_stage b0-dimension-results b0
    ;;
  eda-transport-mh|eda-transport-ph|eda-tool-hang-ph)
    case "$STAGE" in
      eda-transport-mh) require_dataset_ready transport_mh ;;
      eda-transport-ph) require_dataset_ready transport_ph ;;
      eda-tool-hang-ph) require_dataset_ready tool_hang_ph ;;
    esac
    run_task_stage "$STAGE" "$STAGE"
    ;;
  b1-train) run_train transport mh transport_mh ;;
  b2-train) run_train tool_hang ph tool_hang_ph ;;
  train-transport) run_train_only transport mh transport_mh transport-mh-train-only ;;
  train-toolhang) run_train_only tool_hang ph tool_hang_ph tool-hang-ph-train-only ;;
  b1-final)
    require_dataset_ready transport_mh
    [[ -d $ROOT/outputs/robomimic/transport_mh/v21t/runs/BC/seed0 ]]
    gpu_gate final-transport-mh
    run_task_stage final-transport final-transport
    ;;
  b2-final)
    require_dataset_ready tool_hang_ph
    [[ -d $ROOT/outputs/robomimic/tool_hang_ph/v21t/runs/BC/seed0 ]]
    [[ -f $ROOT/outputs/robomimic/transport_mh/v21t/final.json ]]
    gpu_gate final-tool-hang-ph
    run_task_stage final-tool-hang final-tool-hang
    ;;
  summary)
    [[ -f $ROOT/outputs/robomimic/transport_mh/v21t/final.json || -f $ROOT/outputs/robomimic/tool_hang_ph/v21t/final.json ]]
    run_task_stage summary summary
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
