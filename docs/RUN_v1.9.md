# Graph Critic v1.9 — cube-double object-factorized graph

This runbook follows v1.9 S1–S5 in order. It reuses the v1.8b node graphs
and the fixed robot-only dθ checkpoint; it does not modify v1.8b artifacts.
Never start QC before the G2″ and G4 gates pass.

## 0. Inputs and clean repositories

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
V=$ROOT/outputs/cube-double-play/v19
V18=$ROOT/outputs/cube-double-play/v18/v18b
STATE=$ROOT/outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000

cd "$ROOT"
git status -sb
git -C third_party/qc status -sb
git -C third_party/fql status -sb
git -C third_party/dqc status -sb
```

All four repositories must be clean before S1. Confirm that `$STATE` is the
40k checkpoint with params SHA256
`457edaaf0c4aed26963f130a414fd3de3862f45da0b1e2a07a7a01dd5c6f74da` and
reuse `$V18/graphs/task1` through `task5` without rebuilding them.

## 1. S1 — extract single-cube primitives

The archive qpos/qvel arrays provide the state needed for open-loop replay.
The extraction reports release events, accepted one-cube moves, rejected
segments, movement statistics, and simultaneous five-frame cube motion.

```bash
set -euo pipefail
cd "$ROOT"
mkdir -p "$V"
$PY experiments/build_v19_primitives.py --cube-double-dataset "$DATA" \
  --out "$V/primitives"
```

## 2. S2 — build task 1 and 2 layout graphs

Costs are primitive duration plus the fixed 10.5-step transplantation
penalty. Stop if either task has zero goal-reachable layouts.

```bash
set -euo pipefail
cd "$ROOT"
for TASK in 1 2; do
  $PY experiments/build_v19_layout.py --cube-double-dataset "$DATA" \
    --primitives "$V/primitives/primitives.npz" --task "$TASK" \
    --transplant-penalty 10.5 --out "$V/layout/task${TASK}"
done
```

## 3. S3 — G2″ open-loop transplantation audit

The audit samples 200 primitives, 100 per cube, with seed 0. It replays each
sequence from archived qpos/qvel both in the recorded context and with the
other cube moved to a random safe table position. Stop if the script exits
nonzero or `gate_passed` is false.

```bash
set -euo pipefail
cd "$ROOT"
MUJOCO_GL=egl $PY experiments/v19_replay_audit.py \
  --cube-double-dataset "$DATA" --primitives "$V/primitives/primitives.npz" \
  --sample-count 200 --seed 0 --out "$V/g2_replay_audit.json"
```

## 4. S4 — combine layout potentials, compute starts, select γ, G4

For each task, the graph builder maps release-boundary nodes to
`C_layout + 10.5` and resolves the reused v1.8b temporal/bridge graph with
those terminal potentials. It first writes a provisional γ=0.99 target; the
diagnostic selects one of `{0.99, 0.995, 0.999}` from start-state `C` p50 and
rewrites targets with that choice. If no finite start C is available, it keeps
γ=0.99 and records that selection was unavailable. QC must not run unless the
diagnostic exits zero and `G4_passed` is true.

```bash
set -euo pipefail
cd "$ROOT"
for TASK in 1 2; do
  $PY experiments/build_v19_graph.py --cube-double-dataset "$DATA" \
    --primitives "$V/primitives/primitives.npz" \
    --layout-graph "$V/layout/task${TASK}/layout_graph.npz" \
    --reference-graph "$V18/graphs/task${TASK}" --task "$TASK" \
    --gamma 0.99 --transplant-penalty 10.5 --out "$V/graphs/task${TASK}"
done

TASK1_TD="$V18/runs/QC_td/task1/seed0/qc/v18b-cube-t1-qc-td-s0/cube-double-play-singletask-task1-v0/sd00020261114_121009"
TASK2_TD="$V18/runs/QC_td/task2/seed0/qc/v18b-cube-t2-qc-td-s0/cube-double-play-singletask-task2-v0/sd00020261114_134342"
PYTHONPATH="$ROOT:$ROOT/third_party/qc" MUJOCO_GL=egl WANDB_MODE=offline \
  $PY experiments/v19_diagnostics.py --cube-double-dataset "$DATA" \
    --graph-root "$V/graphs" --checkpoint "$STATE" \
    --task1-td-run "$TASK1_TD" --task2-td-run "$TASK2_TD" \
    --episodes 50 --out "$V/g4_diagnostics.json"
```

## 5. S5 — two QC graph runs, only after G4 passes

The diagnostic selects γ separately for each task. Keep the runs sequential.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
V=$ROOT/outputs/cube-double-play/v19
cd "$ROOT/third_party/qc"
for TASK in 1 2; do
  ENV="cube-double-play-singletask-task${TASK}-v0"
  TARGET="$V/graphs/task${TASK}"
  DATASET_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["dataset_id"])' "$TARGET/targets.json")
  GAMMA=$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["tasks"][sys.argv[2]]["gamma_rule"]["selected"])' "$V/g4_diagnostics.json" "$TASK")
  MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda \
  PYTHONPATH="$ROOT:$ROOT/third_party/qc" "$PY" main.py \
    --run_group="v19-cube-t${TASK}-qc-graph-s0" \
    --agent.actor_type=best-of-n --agent.actor_num_samples=32 \
    --agent.action_chunking=True --agent.critic_mode=graph \
    --agent.graph_target_kind=discounted --agent.graph_target_unit=steps \
    --agent.graph_target_gamma="$GAMMA" --agent.discount="$GAMMA" \
    --agent.alpha=100 --agent.batch_size=256 --agent.lr=0.0003 \
    --agent.num_qs=2 --agent.layer_norm=True --agent.q_agg=mean \
    --env_name="$ENV" --ogbench_dataset_path="$DATA" --sparse=False \
    --discount="$GAMMA" --horizon_length=5 \
    --offline_steps=300000 --online_steps=0 --eval_interval=25000 \
    --eval_episodes=50 --save_interval=25000 --seed=0 \
    --graph_targets="$TARGET/targets.npz" --graph_dataset_id="$DATASET_ID" \
    --save_dir="$V/runs/QC_graph/task${TASK}/seed0"
done
```
