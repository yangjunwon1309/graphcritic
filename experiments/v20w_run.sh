#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/url/graphcritic
OUT=$ROOT/outputs/robomimic/can_mg/v20w
DATA=${ROBOMIMIC_CAN_MG_PATH:-$HOME/.robomimic/can/mg/low_dim_sparse_v15.hdf5}
PY=$ROOT/.pixi/envs/bench/bin/python
DQC=$ROOT/third_party/dqc
RUN_STAGE=$ROOT/experiments/v20w_run_stage.sh

if [[ $# != 1 ]]; then
  echo "usage: $0 {a0|dtheta|graph|m1|m2|m3|b}" >&2
  exit 2
fi
STAGE=$1

case "$STAGE" in
  a0|dtheta|graph|b)
    if [[ "$STAGE" == dtheta ]] && ! grep -q '"gates_passed": true' "$OUT/a0.json"; then
      echo "A0 data/protocol gates have not all passed; d_theta training is stopped." >&2
      exit 4
    fi
    if [[ "$STAGE" == graph ]] && [[ ! -f "$OUT/dtheta/step_020000/metadata.json" ]]; then
      echo "20k Can MG d_theta checkpoint is missing." >&2
      exit 4
    fi
    "$RUN_STAGE" "$STAGE" "$OUT" -- "$PY" "$ROOT/experiments/v20w_can_mg.py" \
      --stage "$STAGE"
    ;;
  m1|m2|m3)
    if ! grep -q '"gates_passed": true' "$OUT/a0.json" \
        || ! grep -q '"passed": true' "$OUT/gates_g3_g4.json"; then
      echo "A0 and G3/G4 must pass before DQC training." >&2
      exit 4
    fi
    COMMON=(
      --seed=0 --env_name=can-mg-low_dim --task_mode=robomimic
      --robomimic_task=can --robomimic_dataset_type=mg
      --robomimic_dataset_path="$DATA" --robomimic_cache_dir="$OUT/data"
      --robomimic_protocol=absorbing_goal
      --offline_steps=300000 --log_interval=5000 --eval_interval=50000
      --save_interval=50000 --eval_episodes=50 --video_episodes=0
      --report_success_episode_length_p50=True
      --agent="$DQC/agents/dqc.py" --agent.batch_size=256 --agent.lr=0.0003
      --agent.discount=0.995 --agent.policy_chunk_size=5 --agent.num_qs=2
      --agent.q_agg=mean --agent.best_of_n=4 --agent.flow_steps=10
      --agent.actor_hidden_dims=1024,1024,1024,1024 --agent.actor_layer_norm=True
      --agent.layer_norm=True
    )
    if [[ "$STAGE" == m1 ]]; then
      "$RUN_STAGE" m1 "$OUT" -- "$PY" "$DQC/main.py" \
        --run_group=v20w-can-mg-m1-td-s0 "${COMMON[@]}" \
        --save_dir="$OUT/runs/M1/seed0" --best_of_n_eval_values=4,1 \
        --critic_mode=td --stop_chunk_q_mean_below=0.05 \
        --agent.backup_horizon=25 --agent.use_chunk_critic=True \
        --agent.graph_target_level=chunk --agent.distill_method=expectile \
        --agent.implicit_backup_type=quantile --agent.kappa_d=0.5 \
        --agent.kappa_b=0.9 --agent.bc_weight_mode=none
    elif [[ "$STAGE" == m2 ]]; then
      "$RUN_STAGE" m2 "$OUT" -- "$PY" "$DQC/main.py" \
        --run_group=v20w-can-mg-m2-graph-awr-s0 "${COMMON[@]}" \
        --save_dir="$OUT/runs/M2/seed0" --best_of_n_eval_values=4,1 \
        --critic_mode=graph --graph_targets="$OUT/graph/graph_targets.npz" \
        --bc_weights="$OUT/graph/graph_adv.npy" \
        --agent.backup_horizon=5 --agent.use_chunk_critic=False \
        --agent.graph_target_level=action --agent.bc_weight_mode=graph_adv
    else
      "$RUN_STAGE" m3 "$OUT" -- "$PY" "$DQC/main.py" \
        --run_group=v20w-can-mg-m3-filtered-bc-s0 "${COMMON[@]}" \
        --save_dir="$OUT/runs/M3/seed0" --best_of_n_eval_values=1 \
        --critic_mode=bc --bc_weights="$OUT/graph/filtered_bc_weights.npy" \
        --agent.backup_horizon=25 --agent.use_chunk_critic=True \
        --agent.graph_target_level=chunk --agent.bc_weight_mode=external
    fi
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 2
    ;;
esac
