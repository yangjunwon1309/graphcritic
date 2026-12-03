#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
PY=$ROOT/.pixi/envs/bench/bin/python
DRIVER=$ROOT/experiments/v21e_run_stage.sh
PROTO=$ROOT/experiments/v21bl_desktop.py
QC_TRAIN=$ROOT/experiments/v21bl_qc_train.py
DQC=$ROOT/third_party/dqc

usage() {
  echo "usage: $0 g0 | a-eval TASK STEP | a-summary | b0 TASK METHOD | smoke TASK METHOD | train TASK METHOD | train-record TASK METHOD | e0 can METHOD | eval TASK METHOD SPLIT STEP [EPISODES] | select TASK METHOD | summary-task TASK | summary" >&2
}

if [[ $# -lt 1 ]]; then usage; exit 2; fi
STAGE=$1
shift

task_out() { printf '%s/outputs/robomimic/%s_mh/v21bl' "$ROOT" "$1"; }
gpu_free() {
  local destination=$1 label=$2 rows
  mkdir -p "$destination/logs"
  rows=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
  printf '%s\n' "$rows" > "$destination/logs/${label}.gpu-before.csv"
  if [[ -n $(printf '%s\n' "$rows" | sed '/^[[:space:]]*$/d') ]]; then
    echo "GPU compute process detected; refusing to start ${label}:" >&2
    printf '%s\n' "$rows" >&2
    return 5
  fi
}
run_cpu() {
  local label=$1 destination=$2; shift 2
  "$DRIVER" "$label" "$destination" -- "$PY" "$PROTO" "$@"
}
run_gpu() {
  local label=$1 destination=$2; shift 2
  gpu_free "$destination" "$label"
  "$DRIVER" "$label" "$destination" -- "$@"
}

case "$STAGE" in
  g0)
    OUT=$ROOT/outputs/robomimic/v21bl/wo_graph_screen
    run_cpu g0 "$OUT" g0
    ;;
  a-eval)
    [[ $# == 2 ]] || { usage; exit 2; }
    task=$1 step=$2 OUT=$ROOT/outputs/robomimic/v21bl/wo_graph_screen
    run_gpu "screen-${task}-${step}" "$OUT" "$PY" "$PROTO" a-eval --task "$task" --step "$step"
    ;;
  a-summary)
    OUT=$ROOT/outputs/robomimic/v21bl/wo_graph_screen
    run_cpu a-summary "$OUT" a-summary
    ;;
  b0)
    [[ $# == 2 ]] || { usage; exit 2; }
    task=$1 method=$2 OUT=$(task_out "$task")
    if [[ $method == dqc_td || $method == qc || $method == fql ]]; then
      run_gpu "b0-${method}" "$OUT/$method" "$PY" "$PROTO" b0 --task "$task" --method "$method"
    else
      usage; exit 2
    fi
    ;;
  smoke)
    [[ $# == 2 ]] || { usage; exit 2; }
    task=$1 method=$2 OUT=$ROOT/outputs/robomimic/v21bl/smoke/$1/$2
    [[ $task == can || $task == square || $task == transport ]] || { usage; exit 2; }
    [[ $method == dqc_td || $method == qc || $method == fql ]] || { usage; exit 2; }
    run_gpu "smoke-${task}-${method}" "$OUT" "$PY" "$PROTO" smoke --task "$task" --method "$method"
    ;;
  train)
    [[ $# == 2 ]] || { usage; exit 2; }
    task=$1 method=$2 OUT=$(task_out "$task")
    [[ $task == can || $task == square || $task == transport ]] || { usage; exit 2; }
    [[ $method == dqc_td || $method == qc || $method == fql ]] || { usage; exit 2; }
    run_dir=$OUT/$method/runs/seed0
    if [[ -e $run_dir ]]; then
      echo "refusing to overwrite existing run directory: $run_dir" >&2
      exit 6
    fi
    if [[ $task == transport ]]; then
      dataset=$HOME/.robomimic/transport/mh/low_dim_v15.hdf5
    else
      dataset=$ROOT/outputs/robomimic/${task}_mh/v21/data/gsr_subset.hdf5
    fi
    if [[ $method == dqc_td ]]; then
      env_name=${task}-mh-low_dim
      run_group=v21bl-${task}-dqc-td-s0
      run_gpu "train-${task}-dqc-td" "$OUT/$method" \
        "$PY" "$DQC/main.py" --run_group="$run_group" --seed=0 \
        --env_name="$env_name" --task_mode=robomimic \
        --robomimic_task="$task" --robomimic_dataset_type=mh \
        --robomimic_dataset_path="$dataset" \
        --robomimic_cache_dir="$OUT/data/cache" --robomimic_protocol=absorbing_goal \
        --offline_steps=300000 --log_interval=5000 --eval_interval=0 \
        --save_interval=50000 --eval_episodes=0 --video_episodes=0 \
        --report_success_episode_length_p50=False --critic_mode=td \
        --best_of_n_eval_values=1 --agent="$DQC/agents/dqc.py" \
        --agent.actor_type=adaln_zero --agent.actor_pred_horizon=16 \
        --agent.policy_chunk_size=5 --agent.backup_horizon=25 \
        --agent.use_chunk_critic=True --agent.graph_target_level=chunk \
        --agent.actor_hidden_dims=512,512,512,512 --agent.actor_layer_norm=True \
        --agent.value_hidden_dims=512,512,512,512 --agent.layer_norm=True \
        --agent.batch_size=256 --agent.lr=0.0003 \
        --agent.actor_lr_schedule=warmup_cosine_500_300000 \
        --agent.discount=0.995 --agent.flow_steps=10 --agent.best_of_n=32 \
        --agent.bc_weight_mode=none --agent.distill_method=expectile \
        --agent.kappa_d=0.5 --agent.implicit_backup_type=quantile \
        --agent.kappa_b=0.9 --save_dir="$run_dir"
    else
      h=5 actor=best-of-n chunk=True alpha=100
      if [[ $method == fql ]]; then h=1 actor=distill-ddpg chunk=False alpha=10000; fi
      run_group=v21bl-${task}-${method}-s0
      run_gpu "train-${task}-${method}" "$OUT/$method" \
        "$PY" "$QC_TRAIN" "$task" "$method" "$dataset" "$run_dir" \
        --run_group="$run_group" --seed=0 --env_name="${task}-mh-low_dim" \
        --offline_steps=300000 --online_steps=0 --log_interval=5000 \
        --eval_interval=0 --save_interval=50000 --eval_episodes=0 \
        --video_episodes=0 --discount=0.99 --horizon_length="$h" \
        --agent="$ROOT/third_party/qc/agents/acfql.py" \
        --agent.agent_name=acfql --agent.lr=0.0003 --agent.batch_size=256 \
        --agent.actor_hidden_dims=512,512,512,512 \
        --agent.value_hidden_dims=512,512,512,512 --agent.layer_norm=True \
        --agent.actor_layer_norm=False --agent.discount=0.99 --agent.tau=0.005 \
        --agent.q_agg=mean --agent.alpha="$alpha" --agent.num_qs=2 \
        --agent.flow_steps=10 --agent.normalize_q_loss=False \
        --agent.horizon_length="$h" --agent.action_chunking="$chunk" \
        --agent.actor_type="$actor" --agent.actor_num_samples=32 \
        --agent.critic_mode=td --agent.bc_weight_mode=none \
        --agent.bc_only=False --agent.graph_target_unit=steps \
        --agent.graph_target_kind=regret --agent.graph_target_gamma=0.99 \
        --agent.use_fourier_features=False --agent.fourier_feature_dim=64 \
        --agent.weight_decay=0.0
    fi
    ;;
  train-record)
    [[ $# == 2 ]] || { usage; exit 2; }
    task=$1 method=$2 OUT=$(task_out "$task")
    run_cpu "record-${task}-${method}" "$OUT/$method" train-record --task "$task" --method "$method"
    ;;
  e0)
    [[ $# == 2 && $1 == can ]] || { usage; exit 2; }
    task=$1 method=$2 OUT=$(task_out "$task")
    run_gpu "e0-${task}-${method}" "$OUT/$method" "$PY" "$PROTO" e0 --task "$task" --method "$method" --episodes 1
    ;;
  eval)
    [[ $# == 4 || $# == 5 ]] || { usage; exit 2; }
    task=$1 method=$2 split=$3 step=$4 episodes=${5:-50} OUT=$(task_out "$task")
    run_gpu "eval-${task}-${method}-${split}-${step}" "$OUT/$method" \
      "$PY" "$PROTO" eval --task "$task" --method "$method" --split "$split" --step "$step" --episodes "$episodes"
    ;;
  select)
    [[ $# == 2 ]] || { usage; exit 2; }
    task=$1 method=$2 OUT=$(task_out "$task")
    run_cpu "select-${task}-${method}" "$OUT/$method" select --task "$task" --method "$method"
    ;;
  summary-task)
    [[ $# == 1 ]] || { usage; exit 2; }
    task=$1 OUT=$(task_out "$task")
    run_cpu "summary-${task}" "$OUT" summary-task --task "$task"
    ;;
  summary)
    OUT=$ROOT/outputs/robomimic/v21bl
    run_cpu summary "$OUT" summary
    ;;
  *) usage; exit 2 ;;
esac
