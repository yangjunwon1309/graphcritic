# Graph Critic v2.0 — robomimic MH

This runbook implements the approved Can MH and Square MH recipe. It uses one
run per method and task, all with seed 0. The graph uses V2 physical-time τ;
the 10% better-demo holdout, event thresholds, object cells, and G1 limits
follow the v2.0 specification. All outputs go below
`outputs/robomimic/{can,square}_mh/v20/`.

## Environment and memory wrapper

Run from `/home/url/graphcritic` with the bench Pixi Python. Each stage is a
separate process in a systemd user scope. Immediately before each stage, record
`free -g` and the exact `MemoryMax` computed from `MemAvailable`. The cap is
`min(40% of available RAM, 12 GiB)`. `/usr/bin/time -v` wraps the stage inside
the scope, while `v19_run_with_watch.py` polls the process tree every second,
terminates it above 80% of the cap, and records an abort JSON. Stages run
sequentially; do not launch another until the current one exits.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
cd "$ROOT"
mkdir -p outputs/robomimic/can_mh/v20/logs outputs/robomimic/square_mh/v20/logs
free -g | tee outputs/robomimic/can_mh/v20/logs/free_before_run.txt

run_stage() {
  local task="$1" stage="$2"
  local V="$ROOT/outputs/robomimic/${task}_mh/v20"
  local CAP_BYTES
  CAP_BYTES=$("$PY" experiments/v20_memory.py --record "$V/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${CAP_BYTES}B" \
    /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
    "$PY" experiments/v19_run_with_watch.py \
      --stage "v20-${task}-${stage}" --memory-cap-bytes "$CAP_BYTES" \
      --abort-json "$V/memory_abort_${stage}.json" -- \
      "$PY" experiments/v20_diagnostics.py --stage "$stage" --task "$task" \
      --memory-cap-bytes "$CAP_BYTES" \
    2>&1 | tee "$V/logs/${stage}.time.log"
}

# Run each gate in order. Stop if either task's S1 or G1 returns exit 2.
run_stage can s1
run_stage square s1
run_stage can s2
run_stage square s2
run_stage can s3
run_stage square s3
```

S1 must pass QC row alignment, maximum simulator/object position error below
1 mm, and grasp-event detection for at least 95% of demonstrations for both
tasks. S2 writes the D1 graph, discounted target, G0 comparison target, and
target reload validation. S3 evaluates the held-out 10% of better demos. If
either task fails the G1 median episode Spearman (`≤ -0.8`) or approach
positive-ΔC (`≤ 25%`) gate, stop before training and report τ, cell coverage,
and grasp-transition discontinuities.

## QC training (only if both G1 gates pass)

Use seed 0 and one run for each of QC TD / QC graph × Can / Square. The same
actor is evaluated both with best-of-32 and, under the `eval_bc` prefix, with
one unscored flow-BC proposal. The environment reward treatment is the QC
robomimic default (`sparse=false`): raw rewards are shifted by `-1`, so
non-success rows are `-1` and success rows are `0` for the training dataset.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
cd "$ROOT/third_party/qc"

run_qc() {
  local task="$1" method="$2" gamma="$3"
  local V="$ROOT/outputs/robomimic/${task}_mh/v20"
  local ENV="${task}-mh-low_dim"
  local TARGET="$V/graph/targets.npz"
  local DATASET_ID
  DATASET_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["dataset_id"])' "${TARGET%.npz}.json")
  local GRAPH_HASH
  GRAPH_HASH=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["graph_hash"])' "${TARGET%.npz}.json")
  local CAP_BYTES
  CAP_BYTES=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$V/logs/memory_caps.jsonl" --print-cap)
  local GRAPH_FLAGS=()
  if [[ "$method" == graph ]]; then
    GRAPH_FLAGS=(--agent.critic_mode=graph --agent.graph_target_kind=discounted \
      --agent.graph_target_unit=steps --agent.graph_target_gamma="$gamma" \
      --graph_targets="$TARGET" --graph_dataset_id="$DATASET_ID" \
      --graph_expected_hash="$GRAPH_HASH")
  else
    GRAPH_FLAGS=(--agent.critic_mode=td)
  fi
  systemd-run --user --scope -p "MemoryMax=${CAP_BYTES}B" \
    /usr/bin/time -v env MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda \
      XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
      "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
        --stage "v20-${task}-qc-${method}" --memory-cap-bytes "$CAP_BYTES" \
        --abort-json "$V/runs/QC_${method}/memory_abort.json" -- \
        "$PY" main.py \
        --run_group="v20-${task}-qc-${method}-s0" --seed=0 \
        --env_name="$ENV" --sparse=False --discount="$gamma" --horizon_length=5 \
        --offline_steps=300000 --online_steps=0 --eval_interval=25000 \
        --eval_episodes=50 --save_interval=25000 --log_interval=5000 \
        --agent.actor_type=best-of-n --agent.actor_num_samples=32 \
        --agent.action_chunking=True --agent.alpha=100 --agent.batch_size=256 \
        --agent.lr=0.0003 --agent.num_qs=2 --agent.layer_norm=True \
        --agent.q_agg=mean --agent.discount="$gamma" --eval_bc_also=True \
        "${GRAPH_FLAGS[@]}" \
        --save_dir="$V/runs/QC_${method}/seed0" \
      2>&1 | tee "$V/logs/qc_${method}.time.log"
}

# Read gamma_selected from each task's s2.json. Do not run unless both G1 gates passed.
for task in can square; do
  V="$ROOT/outputs/robomimic/${task}_mh/v20"
  GAMMA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["d1"]["start_states"]["gamma_selection"]["gamma_selected"])' "$V/s2.json")
  run_qc "$task" td "$GAMMA"
  run_qc "$task" graph "$GAMMA"
done
```

The training loop is fixed at 300k offline updates, 25k evaluation intervals,
50 episodes per evaluation, five-step chunks, batch 256, best-of-32, and one
seed. The command sequence is serial. Preserve all time logs, `eval.csv`,
`eval_bc.csv`, flags, configs, checkpoints, and offline W&B directories.
