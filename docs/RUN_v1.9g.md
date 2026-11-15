# Runbook — Graph Critic v1.9g

This workflow rebuilds the task-1 layout costs with destination-only clearance,
then compares two robot-conditioned terminal potentials on the saved 37
successful v1.9f TD rollouts. Each command is a separate process. Before each
stage, `run_stage` calculates `MemoryMax=min(40% of MemAvailable, 12 GiB)`,
starts a one-second in-process RSS watcher, and records `/usr/bin/time -v`.
Stages run sequentially. QC training is permitted only if a variant passes
both monotonicity gates.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
V=$ROOT/outputs/cube-double-play/v19/v19g
V19=$ROOT/outputs/cube-double-play/v19
V18=$ROOT/outputs/cube-double-play/v18/v18b
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
PRIM=$V19/primitives/primitives.npz
STATE=$ROOT/outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000
TROLL=$V19/v19f/eval/T/rollouts.npz
mkdir -p "$V/logs"
free -g | tee "$V/free_before.txt"
run_stage() {
  local name=$1; shift
  local available_kb cap_bytes
  available_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  cap_bytes=$($PY -c 'import sys; a=int(sys.argv[1])*1024; print(min(a*40//100,12*1024**3))' "$available_kb")
  printf 'MemAvailable_kB=%s MemoryMax_bytes=%s\n' "$available_kb" "$cap_bytes" > "$V/logs/${name}.cap.txt"
  systemd-run --user --scope -p "MemoryMax=${cap_bytes}B" \
    /usr/bin/time -v -o "$V/logs/${name}.time.txt" \
    env MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda \
      XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
      "$PY" "$@" --memory-cap-bytes "$cap_bytes" \
      > "$V/logs/${name}.stdout.log" 2>&1
}

run_stage layout-task1 experiments/build_v19_layout.py \
  --cube-double-dataset "$DATA" --primitives "$PRIM" --task 1 \
  --destination-only-noninterference --clearance-m 0.06 --transplant-penalty 10.5 \
  --out "$V/layout/task1"

for VARIANT in v1 v2; do
  run_stage "potential-${VARIANT}" experiments/v19g_workflow.py \
    --mode potential --variant "$VARIANT" --dataset "$DATA" --primitives "$PRIM" \
    --layout-dir "$V/layout/task1" --reference-graph "$V18/graphs/task1" \
    --dtheta-checkpoint "$STATE" --out "$V/potentials/$VARIANT"
  GAMMA=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["gamma_rule"]["selected"])' \
    "$V/potentials/$VARIANT/potential_diagnostics.json")
  run_stage "graph-${VARIANT}" experiments/v19g_workflow.py \
    --mode graph --variant "$VARIANT" --dataset "$DATA" --primitives "$PRIM" \
    --layout-dir "$V/layout/task1" --reference-graph "$V18/graphs/task1" \
    --dtheta-checkpoint "$STATE" --potential "$V/potentials/$VARIANT" \
    --gamma "$GAMMA" --out "$V/graphs/$VARIANT"
  run_stage "validate-${VARIANT}" experiments/v19g_workflow.py \
    --mode validate --variant "$VARIANT" --dataset "$DATA" --primitives "$PRIM" \
    --layout-dir "$V/layout/task1" --reference-graph "$V18/graphs/task1" \
    --dtheta-checkpoint "$STATE" --graph-dir "$V/graphs/$VARIANT" \
    --gamma "$GAMMA" --out "$V/validation/$VARIANT.json"
  run_stage "trajectory-${VARIANT}" experiments/v19g_workflow.py \
    --mode trajectory --variant "$VARIANT" --dataset "$DATA" --primitives "$PRIM" \
    --layout-dir "$V/layout/task1" --reference-graph "$V18/graphs/task1" \
    --dtheta-checkpoint "$STATE" --graph-dir "$V/graphs/$VARIANT" \
    --rollouts "$TROLL" --out "$V/trajectory_C_${VARIANT}.json"
  run_stage "starts-${VARIANT}" experiments/v19g_workflow.py \
    --mode starts --variant "$VARIANT" --dataset "$DATA" --primitives "$PRIM" \
    --layout-dir "$V/layout/task1" --reference-graph "$V18/graphs/task1" \
    --dtheta-checkpoint "$STATE" --graph-dir "$V/graphs/$VARIANT" \
    --out "$V/starts_${VARIANT}.json"
done
```

The monotonicity gate reads `trajectory_C_v1.json` and
`trajectory_C_v2.json`: episode Spearman median must be at most `-0.5`, and
the positive-ΔC fraction in approach must be at most `0.25`. If neither
passes, stop without training and record “cube 실험 종료, robomimic으로 이동”.
If one or both pass, select the passing variant with the lower Spearman median.

If a variant passes, run exactly one QC graph job with its graph target and
selected gamma. Keep it sequential and memory-capped as above.

```bash
VARIANT=v1  # set to the selected passing variant
TARGET=$V/graphs/$VARIANT
GAMMA=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["gamma"])' "$TARGET/result.json")
DATASET_ID=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["dataset_id"])' "$TARGET/targets.json")
available_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
CAP_BYTES=$($PY -c 'import sys; a=int(sys.argv[1])*1024; print(min(a*40//100,12*1024**3))' "$available_kb")
cd "$ROOT/third_party/qc"
systemd-run --user --scope -p "MemoryMax=${CAP_BYTES}B" \
  env MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage "v19g-QC-${VARIANT}" --memory-cap-bytes "$CAP_BYTES" \
    --abort-json "$V/runs/QC_graph/$VARIANT/seed0/memory_abort.json" -- \
    /usr/bin/time -v -o "$V/logs/QC-${VARIANT}.time.txt" "$PY" main.py \
      --run_group="v19g-cube-t1-qc-graph-${VARIANT}-s0" \
      --agent.actor_type=best-of-n --agent.actor_num_samples=32 \
      --agent.action_chunking=True --agent.critic_mode=graph \
      --agent.graph_target_kind=discounted --agent.graph_target_unit=steps \
      --agent.graph_target_gamma="$GAMMA" --agent.discount="$GAMMA" \
      --agent.alpha=100 --agent.batch_size=256 --agent.lr=0.0003 \
      --agent.num_qs=2 --agent.layer_norm=True --agent.q_agg=mean \
      --env_name=cube-double-play-singletask-task1-v0 \
      --ogbench_dataset_path="$DATA" --sparse=False --discount="$GAMMA" \
      --horizon_length=5 --offline_steps=300000 --online_steps=0 \
      --eval_interval=25000 --eval_episodes=50 --save_interval=25000 --seed=0 \
      --graph_targets="$TARGET/targets.npz" --graph_dataset_id="$DATASET_ID" \
      --save_dir="$V/runs/QC_graph/$VARIANT/seed0"
```
