# Graph Critic v1.8c — cube target saturation check

Use the existing v1.8b task graphs and the fixed 40k robot-only dθ checkpoint.
This workflow does not retrain dθ or rebuild any graph. It creates one task 1
QC target artifact at γ=0.999, performs start-state and saved-checkpoint
diagnostics, and runs one QC graph-critic experiment.

## 0. Clean repositories and fixed artifacts

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
V=$ROOT/outputs/cube-double-play/v18
V18B=$V/v18b
V18C=$V/v18c
STATE=$V/dtheta_robot_window5_r40k/step_040000

cd "$ROOT"
git status -sb
git -C third_party/qc status -sb
git -C third_party/fql status -sb
git -C third_party/dqc status -sb
```

All four repositories must be clean before starting. The graph and dθ
checkpoint are fixed inputs:

- Graphs: `$V18B/graphs/task1/` and `$V18B/graphs/task4/`
- Task 1 graph hash: `733e17c18d34aa724e74f380e361b535531a56f84ca474187d8ec0abf063a574`
- dθ checkpoint: `$STATE`, params SHA256
  `457edaaf0c4aed26963f130a414fd3de3862f45da0b1e2a07a7a01dd5c6f74da`

## 1. D1 — nearest graph-node costs for evaluation starts

For each task, collect 50 starts using reset seeds 0–49, match the v1.8b
object tolerances and contact flag, then choose the closest normalized robot
window among matching graph nodes. The reset observation is repeated five
times to form its window.

```bash
set -euo pipefail
cd "$ROOT"
$PY experiments/v18c_diagnostics.py --mode starts --dataset "$DATA" \
  --graph-root "$V18B/graphs" --checkpoint "$STATE" --episodes 50 \
  --out "$V18C/start_costs_task1_task4.json"
```

## 2. D2 — successful episode lengths from saved QC TD checkpoints

This restores each existing 300k QC TD checkpoint and runs 50 evaluation
episodes with reset seeds 0–49. It performs no learning. A success step is the
first environment step with reward 0, which means both cubes are within the
task goal tolerance.

```bash
set -euo pipefail
cd "$ROOT"
RUN1="$V18B/runs/QC_td/task1/seed0/qc/v18b-cube-t1-qc-td-s0/cube-double-play-singletask-task1-v0/sd00020261114_121009"
RUN4="$V18B/runs/QC_td/task4/seed0/qc/v18b-cube-t4-qc-td-s0/cube-double-play-singletask-task4-v0/sd00020261114_170000"
PYTHONPATH="$ROOT:$ROOT/third_party/qc" MUJOCO_GL=egl WANDB_MODE=offline \
  $PY experiments/v18c_diagnostics.py --mode eval --dataset "$DATA" \
  --run-dir "$RUN1" --episodes 50 --out "$V18C/qc_td_task1_success_steps.json"
PYTHONPATH="$ROOT:$ROOT/third_party/qc" MUJOCO_GL=egl WANDB_MODE=offline \
  $PY experiments/v18c_diagnostics.py --mode eval --dataset "$DATA" \
  --run-dir "$RUN4" --episodes 50 --out "$V18C/qc_td_task4_success_steps.json"
```

## 3. Task 1 γ=0.999 target from the existing graph

The command verifies the graph hash and node ordering, reconstructs the
per-state costs from saved float32 `cost_steps`, and checks the existing γ=0.99
target within `1e-5` absolute y tolerance (the original builder used the
pre-serialization float64 costs). Validity, source labels, and loss mask must
match exactly. It does not write or rebuild the graph.

```bash
set -euo pipefail
cd "$ROOT"
$PY experiments/v18c_diagnostics.py --mode target --dataset "$DATA" \
  --graph-root "$V18B/graphs/task1" --gamma 0.999 \
  --out "$V18C/targets_task1_g0999"
```

Read the dataset ID from the generated `targets.json`:

```bash
GRAPH_DATASET_ID=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["dataset_id"])' \
  "$V18C/targets_task1_g0999/targets.json")
```

## 4. One QC graph-critic run

```bash
set -euo pipefail
cd "$ROOT/third_party/qc"
MUJOCO_GL=egl WANDB_MODE=offline PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
  $PY main.py --run_group=v18c-cube-t1-qc-graph-g0999 \
    --agent.actor_type=best-of-n --agent.actor_num_samples=32 \
    --agent.critic_mode=graph --agent.graph_target_kind=discounted \
    --agent.graph_target_unit=steps --agent.graph_target_gamma=0.999 \
    --agent.action_chunking=True --agent.alpha=100 --agent.batch_size=256 \
    --agent.lr=0.0003 --agent.num_qs=2 --agent.layer_norm=True --agent.q_agg=mean \
    --agent.discount=0.999 --env_name=cube-double-play-singletask-task1-v0 \
    --ogbench_dataset_path="$DATA" --sparse=False --discount=0.999 \
    --horizon_length=5 --offline_steps=300000 --online_steps=0 \
    --eval_interval=25000 --eval_episodes=50 --save_interval=25000 --seed=0 \
    --graph_targets="$V18C/targets_task1_g0999/targets.npz" \
    --graph_dataset_id="$GRAPH_DATASET_ID" \
    --save_dir="$V18C/qc_graph_task1_g0999"
```

Do not start any additional task, seed, or method run for v1.8c.
