#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(printenv GRAPHCRITIC_ROOT 2>/dev/null || true)
if [[ -z $ROOT ]]; then ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd); fi
OUT=$ROOT/outputs/robomimic/tool_hang_ph/v21t_th_gc
PY=$ROOT/.pixi/envs/bench/bin/python
DQC=$ROOT/third_party/dqc
DRIVER=$ROOT/experiments/v21t_th_gc_stage.sh
TASK=$ROOT/experiments/v21t_th_gc.py

if [[ $# != 1 ]]; then
  echo "usage: $0 {gate|recount|graph|targets|b0|train-graph|checkpoint-audit}" >&2
  exit 2
fi
STAGE=$1

pass_json() {
  local path=$1
  [[ -f $path ]] || { echo "required gate is missing: $path" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$path"
}

gpu_gate() {
  mkdir -p "$OUT/logs"
  local name=$1 listing rows
  listing=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv)
  printf '%s\n' "$listing" > "$OUT/logs/$name.gpu-before.csv"
  printf '%s\n' "$listing"
  rows=$(printf '%s\n' "$listing" | tail -n +2 | sed '/^[[:space:]]*$/d' | wc -l)
  if [[ $rows -ne 0 ]]; then
    echo "GPU compute process detected; refusing to start $name" >&2
    return 5
  fi
}

run_task() {
  local name=$1 stage=$2
  shift 2
  "$DRIVER" "$name" -- "$PY" "$TASK" --stage "$stage" "$@"
}

train_graph() {
  pass_json "$OUT/b0.json"
  pass_json "$OUT/graph/g3_weights_targets.json"
  gpu_gate graph-train
  local save_dir=$OUT/runs/GRAPH/seed0
  local data=$HOME/.robomimic/tool_hang/ph/low_dim_v15.hdf5
  local cache=$OUT/data/cache
  local args=(
    --run_group=v21t-th-gc-tool-hang-ph-graph-s0
    --seed=0 --env_name=tool_hang-ph-low_dim --task_mode=robomimic
    --robomimic_task=tool_hang --robomimic_dataset_type=ph
    --robomimic_dataset_path="$data" --robomimic_cache_dir="$cache"
    --robomimic_protocol=absorbing_goal --offline_steps=300000 --log_interval=5000
    --eval_interval=0 --save_interval=50000 --eval_episodes=0 --video_episodes=0
    --report_success_episode_length_p50=False --agent="$DQC/agents/dqc.py"
    --agent.actor_type=adaln_zero --agent.actor_pred_horizon=16 --agent.policy_chunk_size=5
    --agent.backup_horizon=5 --agent.use_chunk_critic=False
    --agent.graph_target_level=action --agent.actor_hidden_dims=512,512,512,512
    --agent.actor_layer_norm=True --agent.value_hidden_dims=1024,1024,1024,1024
    --agent.layer_norm=True --agent.batch_size=256 --agent.lr=0.0003
    --agent.actor_lr_schedule=warmup_cosine_500_300000 --agent.discount=0.995
    --agent.flow_steps=10 --agent.best_of_n=1 --agent.bc_weight_mode=external
    --best_of_n_eval_values=1 --critic_mode=graph --save_dir="$save_dir"
    --graph_targets="$OUT/graph/graph_targets.npz"
    --bc_weights="$OUT/graph/gsr_retrieval_weights.npy"
  )
  "$DRIVER" graph-train -- "$PY" "$DQC/main.py" "${args[@]}"
}

case "$STAGE" in
  gate)
    run_task gate gate
    pass_json "$OUT/gates_pregraph.json"
    ;;
  recount)
    pass_json "$OUT/gates_pregraph.json"
    run_task recount recount
    ;;
  graph)
    pass_json "$OUT/gates_pregraph.json"
    run_task graph graph
    pass_json "$OUT/graph/graph_gates.json"
    ;;
  targets)
    pass_json "$OUT/graph/graph_gates.json"
    run_task targets targets
    pass_json "$OUT/graph/g3_weights_targets.json"
    ;;
  b0)
    pass_json "$OUT/graph/g3_weights_targets.json"
    gpu_gate b0
    run_task b0 b0
    pass_json "$OUT/b0.json"
    ;;
  train-graph)
    train_graph
    ;;
  checkpoint-audit)
    run_task checkpoint-audit checkpoint-audit
    pass_json "$OUT/training.json"
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
