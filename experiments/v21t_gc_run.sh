#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DQC=$ROOT/third_party/dqc
OUT=$ROOT/outputs/robomimic/transport_mh/v21t_gc
STAGE_DRIVER=$ROOT/experiments/v21e_run_stage.sh
TASK_SCRIPT=$ROOT/experiments/v21t_gc_transport.py

if [[ $# != 1 ]]; then
  echo "usage: $0 {data|audit|graph|g2|targets|g3|b0|train-bc|train-graph|summary}" >&2
  exit 2
fi
STAGE=$1

pass_json() {
  local path=$1
  [[ -f $path ]] || { echo "required gate is missing: $path" >&2; return 4; }
  "$PY" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("passed") else 4)' "$path"
}

run_script_stage() {
  local name=$1; shift
  "$STAGE_DRIVER" "$name" "$OUT" -- "$PY" "$TASK_SCRIPT" "$@"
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

train() {
  local condition=$1 mode=$2
  local stage_name="transport-mh-${condition,,}"
  local save_dir=$OUT/runs/$condition/seed0
  local data_path=$OUT/data/wo_subset.hdf5
  local cache=$OUT/data/cache
  [[ -f $data_path ]] || { echo "Transport WO subset missing" >&2; return 4; }
  pass_json "$OUT/b0.json"
  pass_json "$OUT/g3_gate.json"
  gpu_gate "$stage_name"
  local horizon=5 use_chunk=false target_level=action weight_mode=gsr
  if [[ $mode == bc ]]; then
    horizon=16
    use_chunk=true
    target_level=chunk
    weight_mode=none
  fi
  local args=(
    --run_group="v21t-gc-transport-wo-${condition,,}-s0"
    --seed=0 --env_name=transport-mh-low_dim --task_mode=robomimic
    --robomimic_task=transport --robomimic_dataset_type=mh
    --robomimic_dataset_path="$data_path" --robomimic_cache_dir="$cache"
    --robomimic_protocol=absorbing_goal --offline_steps=300000 --log_interval=5000
    --eval_interval=0 --save_interval=50000 --eval_episodes=0 --video_episodes=0
    --report_success_episode_length_p50=False --agent="$DQC/agents/dqc.py"
    --agent.actor_type=adaln_zero --agent.actor_pred_horizon=16 --agent.policy_chunk_size=5
    --agent.backup_horizon="$horizon" --agent.use_chunk_critic="$use_chunk"
    --agent.graph_target_level="$target_level" --agent.actor_hidden_dims=512,512,512,512
    --agent.actor_layer_norm=True --agent.value_hidden_dims=1024,1024,1024,1024
    --agent.layer_norm=True --agent.batch_size=256 --agent.lr=0.0003
    --agent.actor_lr_schedule=warmup_cosine_500_300000 --agent.discount=0.995
    --agent.flow_steps=10 --agent.best_of_n=1 --agent.bc_weight_mode="$weight_mode"
    --best_of_n_eval_values=1 --critic_mode="$mode" --save_dir="$save_dir"
  )
  if [[ $mode == graph ]]; then
    args+=(--graph_targets="$OUT/graph/graph_targets.npz")
  fi
  "$STAGE_DRIVER" "$stage_name" "$OUT" -- "$PY" "$DQC/main.py" "${args[@]}"
  local run_dir eval_files
  run_dir=$(find "$save_dir" -type f -name 'params_300000.pkl' -print -quit | xargs -r dirname)
  [[ -n $run_dir ]] || { echo "300k checkpoint missing from $condition" >&2; return 4; }
  eval_files=$(find "$run_dir" -type f -name 'eval.csv' -print)
  while IFS= read -r eval_file; do
    [[ -z $eval_file ]] && continue
    local lines
    lines=$(wc -l < "$eval_file")
    if [[ $lines -gt 1 ]]; then
      echo "evaluation rows found in $eval_file" >&2
      return 4
    fi
  done <<< "$eval_files"
  if [[ -f $run_dir/evaluation_wall_times.jsonl ]]; then
    [[ ! -s $run_dir/evaluation_wall_times.jsonl ]] || { echo "evaluation wall-time records found" >&2; return 4; }
  fi
  printf 'condition=%s\nrun_dir=%s\neval_interval=0\nevaluation_rows=0\n' "$condition" "$run_dir" \
    > "$OUT/logs/${stage_name}.no-evaluation.txt"
}

case "$STAGE" in
  data) run_script_stage data --stage=data ;;
  audit)
    [[ -f $OUT/data_manifest.json ]] || { echo "run data stage first" >&2; exit 4; }
    run_script_stage audit --stage=audit
    pass_json "$OUT/gates_pregraph.json"
    ;;
  graph)
    pass_json "$OUT/gates_pregraph.json"
    run_script_stage graph --stage=graph
    pass_json "$OUT/graph/graph_gates.json"
    ;;
  g2)
    pass_json "$OUT/graph/graph_gates.json"
    run_script_stage g2 --stage=g2
    pass_json "$OUT/g2_gate.json"
    ;;
  targets)
    pass_json "$OUT/g2_gate.json"
    run_script_stage targets --stage=targets
    pass_json "$OUT/graph/g3_weights_targets.json"
    ;;
  g3)
    pass_json "$OUT/graph/g3_weights_targets.json"
    run_script_stage g3 --stage=g3
    pass_json "$OUT/g3_gate.json"
    ;;
  b0)
    pass_json "$OUT/g3_gate.json"
    gpu_gate b0
    run_script_stage b0 --stage=b0
    pass_json "$OUT/b0.json"
    ;;
  train-bc) train BC bc ;;
  train-graph) train GRAPH graph ;;
  summary)
    run_script_stage summary --stage=summary
    ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
