#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
OUT=$ROOT/outputs/robomimic/transport_mh/v21t_mh_gc
PY=$ROOT/.pixi/envs/bench/bin/python
DQC=$ROOT/third_party/dqc
STAGE_RUNNER=$ROOT/experiments/v21t_mh_gc_run_stage.sh
TASK=$ROOT/experiments/v21t_mh_gc_transport.py

if [[ $# != 1 ]]; then
  echo "usage: $0 {g0|graph|g2|targets|g3|b0|train-graph|checkpoint-audit|summary}" >&2
  exit 2
fi
STAGE=$1

pass_json() {
  local path=$1 key=${2:-passed}
  [[ -f $path ]] || { echo "required gate missing: $path" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get(sys.argv[2]) else 4)' "$path" "$key"
}

run_task() {
  local name=$1 stage=$2
  shift 2
  "$STAGE_RUNNER" "$name" -- "$PY" "$TASK" "$stage" "$@"
}

gpu_gate() {
  mkdir -p "$OUT/logs"
  local name=$1 listing
  listing=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv)
  printf '%s\n' "$listing" > "$OUT/logs/${name}.gpu-before.csv"
  printf '%s\n' "$listing"
  if [[ $(printf '%s\n' "$listing" | tail -n +2 | sed '/^[[:space:]]*$/d' | wc -l) -ne 0 ]]; then
    echo "GPU compute process detected; refusing to start $name" >&2
    return 5
  fi
}

stage_task() {
  local name=$1 task_stage=$2
  "$STAGE_RUNNER" "$name" -- "$PY" "$TASK" "$task_stage"
}

train_graph() {
  pass_json "$OUT/g0_g1_pregraph.json"
  pass_json "$OUT/g2_gate.json"
  pass_json "$OUT/g3_gate.json"
  pass_json "$OUT/b0.json"
  local save_dir=$OUT/runs/GRAPH/seed0
  if [[ -d $save_dir ]] && find "$save_dir" -type f -print -quit | grep -q .; then
    echo "GRAPH output already exists; refusing to overwrite: $save_dir" >&2
    return 4
  fi
  gpu_gate graph-train
  "$STAGE_RUNNER" graph-train -- env JAX_PLATFORMS=cuda \
    "$PY" "$DQC/main.py" --run_group=v21t-mh-gc-transport-graph-s0 \
    --seed=0 --env_name=transport-mh-low_dim --task_mode=robomimic \
    --robomimic_task=transport --robomimic_dataset_type=mh \
    --robomimic_dataset_path="$HOME/.robomimic/transport/mh/low_dim_v15.hdf5" \
    --robomimic_cache_dir="$OUT/data/cache" --robomimic_protocol=absorbing_goal \
    --offline_steps=300000 --log_interval=5000 --eval_interval=0 --save_interval=50000 \
    --eval_episodes=0 --video_episodes=0 --report_success_episode_length_p50=False \
    --agent="$DQC/agents/dqc.py" --agent.actor_type=adaln_zero \
    --agent.actor_pred_horizon=16 --agent.policy_chunk_size=5 --agent.backup_horizon=5 \
    --agent.use_chunk_critic=False --agent.graph_target_level=action \
    --agent.actor_hidden_dims=512,512,512,512 --agent.actor_layer_norm=True \
    --agent.value_hidden_dims=1024,1024,1024,1024 --agent.layer_norm=True \
    --agent.batch_size=256 --agent.lr=0.0003 --agent.actor_lr_schedule=warmup_cosine_500_300000 \
    --agent.discount=0.995 --agent.flow_steps=10 --agent.best_of_n=1 \
    --agent.bc_weight_mode=external --bc_weights="$OUT/graph/gsr_retrieval_weights.npy" \
    --graph_targets="$OUT/graph/graph_targets.npz" --best_of_n_eval_values=1 \
    --critic_mode=graph --save_dir="$save_dir"
  stage_task checkpoint-audit checkpoint-audit
}

case "$STAGE" in
  g0)
    stage_task g0 g0
    pass_json "$OUT/g0_g1_pregraph.json"
    ;;
  graph)
    pass_json "$OUT/g0_g1_pregraph.json"
    stage_task graph graph
    ;;
  g2)
    [[ -f $OUT/graph/graph_gates.json ]] || { echo "run graph first" >&2; exit 4; }
    stage_task g2 g2
    pass_json "$OUT/g2_gate.json"
    ;;
  targets)
    pass_json "$OUT/g2_gate.json"
    stage_task targets targets
    ;;
  g3)
    [[ -f $OUT/graph/g3_weights_targets.json ]] || { echo "run targets first" >&2; exit 4; }
    stage_task g3 g3
    pass_json "$OUT/g3_gate.json"
    ;;
  b0)
    pass_json "$OUT/g3_gate.json"
    gpu_gate b0
    "$STAGE_RUNNER" b0 -- env JAX_PLATFORMS=cuda "$PY" "$TASK" b0
    pass_json "$OUT/b0.json"
    ;;
  train-graph) train_graph ;;
  checkpoint-audit)
    [[ -f $OUT/logs/graph-train.resources.json ]] || { echo "training resource record missing" >&2; exit 4; }
    stage_task checkpoint-audit checkpoint-audit
    ;;
  summary)
    stage_task summary summary
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
