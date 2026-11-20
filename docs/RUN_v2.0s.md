# v2.0s robomimic absorbing-goal DQC protocol

All outputs are isolated under `outputs/robomimic/{can,square}_mh/v20s/`.
The stage runner refuses to start unless root, QC, FQL, and DQC are clean. It
recomputes `MemoryMax=min(40% × MemAvailable, 12 GiB)` before every process,
uses a one-second recursive psutil watcher that stops above 80%, records an
abort JSON, and wraps every stage in `/usr/bin/time -v`. Stages run in separate
processes, one at a time, with the bench interpreter and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## Gate sequence

Run these commands serially. A nonzero exit or any `passed: false` gate blocks
all training. For each task, G0/G1 precede graph reconstruction G3, followed by
the DQC sampler check G2, actor-row count G4, and the QC code audit.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
RUN_STAGE=$ROOT/experiments/v20s_run_stage.sh
CAN=$ROOT/outputs/robomimic/can_mh/v20s
SQUARE=$ROOT/outputs/robomimic/square_mh/v20s

cd "$ROOT"
"$RUN_STAGE" can-g0 "$CAN" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g0 --task can
"$RUN_STAGE" can-g1 "$CAN" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g1 --task can
"$RUN_STAGE" can-g3 "$CAN" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g3 --task can
"$RUN_STAGE" can-g2 "$CAN" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g2 --task can
"$RUN_STAGE" can-g4 "$CAN" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g4 --task can
"$RUN_STAGE" can-qc "$CAN" -- "$PY" "$ROOT/experiments/v20s_prepare.py" qc --task can

"$RUN_STAGE" square-g0 "$SQUARE" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g0 --task square
"$RUN_STAGE" square-g1 "$SQUARE" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g1 --task square
"$RUN_STAGE" square-g3 "$SQUARE" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g3 --task square
"$RUN_STAGE" square-g2 "$SQUARE" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g2 --task square
"$RUN_STAGE" square-g4 "$SQUARE" -- "$PY" "$ROOT/experiments/v20s_prepare.py" g4 --task square
"$RUN_STAGE" square-qc "$SQUARE" -- "$PY" "$ROOT/experiments/v20s_prepare.py" qc --task square
```

Check both tasks' G0–G3 outputs before proceeding. G4 and QC are measurement
outputs; neither modifies a graph or training artifact used by the gates.

## DQC training

All four runs use seed 0, 300k updates, batch 256, learning rate `3e-4`,
discount `0.995`, evaluation and checkpoint intervals of 50k, 50 reset seeds,
and DQC defaults (1024×4 actor/critic MLPs, layer normalization, two Q heads,
mean aggregation, 10 flow steps, `tau=0.005`, `κ_d=0.5`, `κ_b=0.9`). TD uses
`h=25`, `h_a=5`, expectile action distillation, and quantile value backup.
Graph uses direct h=5 action-critic targets and disables the h=25 critic.

```bash
DQC=$ROOT/third_party/dqc
cd "$DQC"

# S1: Square TD; N=4 and N=1. Stop at 20k if chunk-critic q_mean < 0.05.
"$RUN_STAGE" square-td-train "$SQUARE" -- "$PY" main.py \
  --run_group=v20s-square-dqc-td-s0 --seed=0 --env_name=square-mh-low_dim \
  --task_mode=robomimic --robomimic_task=square --robomimic_protocol=absorbing_goal \
  --save_dir="$SQUARE/runs/S1/seed0" --offline_steps=300000 --log_interval=5000 \
  --eval_interval=50000 --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
  --best_of_n_eval_values=4,1 --critic_mode=td --agent=agents/dqc.py \
  --agent.batch_size=256 --agent.lr=0.0003 --agent.discount=0.995 \
  --agent.policy_chunk_size=5 --agent.backup_horizon=25 \
  --agent.use_chunk_critic=True --agent.graph_target_level=chunk \
  --agent.num_qs=2 --agent.q_agg=mean --agent.best_of_n=4 \
  --agent.distill_method=expectile --agent.implicit_backup_type=quantile \
  --agent.kappa_d=0.5 --agent.kappa_b=0.9 --agent.bc_weight_mode=none \
  --stop_chunk_q_mean_below=0.05

# S2: Square graph+AWR; N=4.
SQUARE_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_id"])' \
  "$SQUARE/dqc/graph_targets.json")
"$RUN_STAGE" square-graph-train "$SQUARE" -- "$PY" main.py \
  --run_group=v20s-square-dqc-graph-s0 --seed=0 --env_name=square-mh-low_dim \
  --task_mode=robomimic --robomimic_task=square --robomimic_protocol=absorbing_goal \
  --save_dir="$SQUARE/runs/S2/seed0" --offline_steps=300000 --log_interval=5000 \
  --eval_interval=50000 --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
  --best_of_n_eval_values=4 --critic_mode=graph --agent=agents/dqc.py \
  --graph_targets="$SQUARE/dqc/graph_targets.npz" --graph_dataset_id="$SQUARE_ID" \
  --bc_weights="$SQUARE/dqc/graph_adv.npy" --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.discount=0.995 --agent.policy_chunk_size=5 --agent.backup_horizon=5 \
  --agent.use_chunk_critic=False --agent.graph_target_level=action \
  --agent.num_qs=2 --agent.q_agg=mean --agent.best_of_n=4 \
  --agent.bc_weight_mode=graph_adv

# C1: Can TD; N=4 and N=1; same 20k q_mean stop gate.
"$RUN_STAGE" can-td-train "$CAN" -- "$PY" main.py \
  --run_group=v20s-can-dqc-td-s0 --seed=0 --env_name=can-mh-low_dim \
  --task_mode=robomimic --robomimic_task=can --robomimic_protocol=absorbing_goal \
  --save_dir="$CAN/runs/C1/seed0" --offline_steps=300000 --log_interval=5000 \
  --eval_interval=50000 --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
  --best_of_n_eval_values=4,1 --critic_mode=td --agent=agents/dqc.py \
  --agent.batch_size=256 --agent.lr=0.0003 --agent.discount=0.995 \
  --agent.policy_chunk_size=5 --agent.backup_horizon=25 \
  --agent.use_chunk_critic=True --agent.graph_target_level=chunk \
  --agent.num_qs=2 --agent.q_agg=mean --agent.best_of_n=4 \
  --agent.distill_method=expectile --agent.implicit_backup_type=quantile \
  --agent.kappa_d=0.5 --agent.kappa_b=0.9 --agent.bc_weight_mode=none \
  --stop_chunk_q_mean_below=0.05

# C2: Can graph+AWR; N=4.
CAN_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_id"])' \
  "$CAN/dqc/graph_targets.json")
"$RUN_STAGE" can-graph-train "$CAN" -- "$PY" main.py \
  --run_group=v20s-can-dqc-graph-s0 --seed=0 --env_name=can-mh-low_dim \
  --task_mode=robomimic --robomimic_task=can --robomimic_protocol=absorbing_goal \
  --save_dir="$CAN/runs/C2/seed0" --offline_steps=300000 --log_interval=5000 \
  --eval_interval=50000 --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
  --best_of_n_eval_values=4 --critic_mode=graph --agent=agents/dqc.py \
  --graph_targets="$CAN/dqc/graph_targets.npz" --graph_dataset_id="$CAN_ID" \
  --bc_weights="$CAN/dqc/graph_adv.npy" --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.discount=0.995 --agent.policy_chunk_size=5 --agent.backup_horizon=5 \
  --agent.use_chunk_critic=False --agent.graph_target_level=action \
  --agent.num_qs=2 --agent.q_agg=mean --agent.best_of_n=4 \
  --agent.bc_weight_mode=graph_adv
```

After S1 and C1 complete, run the requested 300k TD output check once per task:

```bash
cd "$ROOT"
"$RUN_STAGE" square-posttrain "$SQUARE" -- "$PY" "$ROOT/experiments/v20s_prepare.py" posttrain --task square
"$RUN_STAGE" can-posttrain "$CAN" -- "$PY" "$ROOT/experiments/v20s_prepare.py" posttrain --task can
```
