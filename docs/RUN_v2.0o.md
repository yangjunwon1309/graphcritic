# v2.0o robomimic QC/DQC comparison runbook

All artifacts are isolated under `outputs/robomimic/{can,square}_mh/v20o/`.
The QC training runs, graph targets, and AWR weights are read-only inputs. The
stage runner checks that root, QC, FQL, and DQC are clean, records `free -g`,
recomputes `MemoryMax=min(40% × MemAvailable, 12 GiB)`, and launches each
stage in its own user systemd scope under `/usr/bin/time -v`. A one-second
recursive psutil watcher aborts above 80% of the cap and writes JSON. The
runner sets `MUJOCO_GL=egl`, `JAX_PLATFORMS=cuda`, and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Run the stages sequentially.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
QC=$ROOT/third_party/qc
DQC=$ROOT/third_party/dqc
PY=$ROOT/.pixi/envs/bench/bin/python
RUN_STAGE=$ROOT/experiments/v20o_run_stage.sh
CAN=$ROOT/outputs/robomimic/can_mh/v20o
SQUARE=$ROOT/outputs/robomimic/square_mh/v20o
```

## Prepare DQC gamma-power graph targets

The existing QC discounted unit-success return `Y` is converted to the
equivalent DQC label `1-(1-γ)Y`. QC row order, validity, and loss masks are
preserved. The artifact records hashes for targets, observations, and actions.

```bash
cd "$ROOT"
"$RUN_STAGE" prepare-can "$CAN" -- \
  "$PY" "$ROOT/experiments/v20o_dqc_targets.py" --task can --output "$CAN/dqc"
"$RUN_STAGE" prepare-square "$SQUARE" -- \
  "$PY" "$ROOT/experiments/v20o_dqc_targets.py" --task square --output "$SQUARE/dqc"
```

## Re-evaluate QC checkpoints

Every 25k checkpoint from 25k through 300k exists for all four QC runs, so no
QC run is retrained. Each separate process re-evaluates N=1 and N=4 on reset
seeds 0–49 using the v2.0h nested candidate evaluator.

```bash
cd "$ROOT"
for TASK in can square; do
  if [[ $TASK == can ]]; then
    OUT=$CAN
    TD=$ROOT/outputs/robomimic/can_mh/v20f/runs/QC_td/seed0/qc/v20f-can-qc-td-s0/can-mh-low_dim/sd00020261116_125641
    GRAPH=$ROOT/outputs/robomimic/can_mh/v20g/runs/QC_graph_adv/seed0/qc/v20g-can-qc-graph-adv-s0/can-mh-low_dim/sd00020261116_185708
  else
    OUT=$SQUARE
    TD=$ROOT/outputs/robomimic/square_mh/v20g/runs/QC_td/seed0/qc/v20g-square-qc-td-s0/square-mh-low_dim/sd00020261116_213202
    GRAPH=$ROOT/outputs/robomimic/square_mh/v20l/runs/AWR/seed0/qc/v20l-square-qc-graph-awr-s0/square-mh-low_dim/sd00020261118_112555
  fi
  for METHOD in td graph; do
    RUN=$TD
    if [[ $METHOD == graph ]]; then RUN=$GRAPH; fi
    for STEP in 25000 50000 75000 100000 125000 150000 175000 200000 225000 250000 275000 300000; do
      "$RUN_STAGE" "qc-${TASK}-${METHOD}-${STEP}" "$OUT" -- \
        "$PY" "$ROOT/experiments/v20h_nsweep_eval.py" \
        --run-dir "$RUN" --checkpoint "$RUN/params_${STEP}.pkl" \
        --checkpoint-step "$STEP" --run-label "$METHOD" --seed 0 --episodes 50 \
        --candidate-counts 1 4 --output "$OUT/qc/${METHOD}/step_${STEP}.json"
    done
  done
done
```

## DQC training

DQC defaults are actor/critic MLPs 1024×4, layer normalization, 2 Q heads,
mean-Q aggregation, 10 flow steps, `tau=0.005`, `kappa_d=0.5`, `kappa_b=0.9`,
expectile action distillation, and quantile value backup. Common settings are
seed 0, batch 256, learning rate `3e-4`, γ=0.995, 300k updates, checkpoint and
evaluation every 25k, 50 reset seeds, and training evaluation N=1 and N=4. TD
uses `h=25`, `h_a=5`, the h=25 critic, distillation, and value. Graph/AWR uses
direct h=5 action-critic gamma-power targets, disables the h=25 critic path,
and applies the existing unnormalized graph-advantage weights to actor BC.

Run the following block once per task, method, in order: Can TD, Can graph,
Square TD, Square graph. The graph command's weight path is v20g for Can and
v20l for Square.

```bash
cd "$DQC"
TASK=can
OUT=$CAN
WEIGHTS=$ROOT/outputs/robomimic/can_mh/v20g/weights/graph_adv.npy
```

TD:

```bash
"$RUN_STAGE" "dqc-${TASK}-td-train" "$OUT" -- "$PY" main.py \
  --run_group="v20o-${TASK}-dqc-td-s0" --seed=0 --env_name="${TASK}-mh-low_dim" \
  --task_mode=robomimic --save_dir="$OUT/runs/DQC_td/seed0" \
  --offline_steps=300000 --log_interval=5000 --eval_interval=25000 \
  --save_interval=25000 --eval_episodes=50 --video_episodes=0 \
  --best_of_n_eval_values=1,4 --critic_mode=td --agent=agents/dqc.py \
  --agent.batch_size=256 --agent.lr=0.0003 --agent.discount=0.995 \
  --agent.policy_chunk_size=5 --agent.backup_horizon=25 \
  --agent.use_chunk_critic=True --agent.graph_target_level=chunk \
  --agent.num_qs=2 --agent.q_agg=mean --agent.best_of_n=4 \
  --agent.bc_weight_mode=none
```

Graph+AWR:

```bash
DATASET_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_id"])' "$OUT/dqc/prepare.json")
"$RUN_STAGE" "dqc-${TASK}-graph-train" "$OUT" -- "$PY" main.py \
  --run_group="v20o-${TASK}-dqc-graph-s0" --seed=0 --env_name="${TASK}-mh-low_dim" \
  --task_mode=robomimic --save_dir="$OUT/runs/DQC_graph/seed0" \
  --offline_steps=300000 --log_interval=5000 --eval_interval=25000 \
  --save_interval=25000 --eval_episodes=50 --video_episodes=0 \
  --best_of_n_eval_values=1,4 --critic_mode=graph --agent=agents/dqc.py \
  --graph_targets="$OUT/dqc/graph_targets.npz" --graph_dataset_id="$DATASET_ID" \
  --bc_weights="$WEIGHTS" --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.discount=0.995 --agent.policy_chunk_size=5 --agent.backup_horizon=5 \
  --agent.use_chunk_critic=False --agent.graph_target_level=action \
  --agent.num_qs=2 --agent.q_agg=mean --agent.best_of_n=4 \
  --agent.bc_weight_mode=graph_adv
```

Execute the TD and graph blocks in order for Can, then Square. For Square set
`TASK=square`, `OUT=$SQUARE`, and
`WEIGHTS=$ROOT/outputs/robomimic/square_mh/v20l/weights/graph_adv.npy`.

## DQC paired checkpoint evaluation

After each run completes, locate its checkpoint run directory (the directory
containing `flags.json`). Each per-checkpoint process uses the nested N=1/4
proposal prefix and reset seeds 0–49.

```bash
cd "$DQC"
TASK=can
OUT=$CAN
RUN=$(find "$OUT/runs/DQC_td/seed0" -name flags.json -printf '%h\n' -quit)
for STEP in 200000 250000 300000; do
  "$RUN_STAGE" "dqc-${TASK}-td-${STEP}-paired-eval" "$OUT" -- \
    "$PY" experiments/v20o_nsweep_eval.py --run-dir "$RUN" \
    --checkpoint-step "$STEP" --task "$TASK" --episodes 50 \
    --output "$OUT/eval/td_step_${STEP}.json"
done
```

For graph, use the graph run directory and add `--graph-targets
"$OUT/dqc/graph_targets.npz" --bc-weights "$WEIGHTS"`; write to
`$OUT/eval/graph_step_<STEP>.json`. Repeat for Square. Compare graph against TD
within each task/backend using the same reset seed and N.
