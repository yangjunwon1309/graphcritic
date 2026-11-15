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

Before S2, record `free -g`. Set the hard process-tree memory cap to
`min(40% of MemAvailable, 12 GiB)`. `systemd-run --user --scope` is available
on the reference machine; every command below is also wrapped in
`/usr/bin/time -v`, and the Python stage has a 5-second psutil RSS watchdog
that writes a `memory_abort*.json` record and terminates above 80% of the cap.
Never run two v1.9 processes at the same time.

```bash
set -euo pipefail
free -g | tee "$V/free_before_s2.txt"
AVAILABLE_KB=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
CAP_BYTES=$($PY -c 'import sys; a=int(sys.argv[1])*1024; print(min(int(a*.40), 12*1024**3))' "$AVAILABLE_KB")
printf 'MemAvailable_kB=%s MemoryMax_bytes=%s MemoryMax_GiB=%.3f\n' \
  "$AVAILABLE_KB" "$CAP_BYTES" "$($PY -c 'import sys; print(int(sys.argv[1])/1024**3)' "$CAP_BYTES")" \
  | tee "$V/memory_cap.txt"
mkdir -p "$V/logs"
```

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

## 2. S2 — compact layout graph, premeasure first

The search uses only numeric cell vocabularies, an integer state ID for
`(cell0,support0,cell1,support1)`, one float32 cost vector, a no-duplicate
indexed heap, end-cell CSR, and precomputed packed non-interference masks.
Edges are generated when a state is popped. The 10% sample uses primitive
indices selected with seed 0; it still includes release, goal, and seed 0–49
evaluation-start cells. Its extrapolation baseline is captured after fixed
inputs and evaluation starts are prepared, so it scales graph-search memory
with state count and primitive-dependent memory with primitive count. First
run the sample, then apply the recorded linear extrapolation. **Do not run the full graphs unless estimated peak RSS is at
most 70% of the hard cap.**

```bash
set -euo pipefail
cd "$ROOT"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" experiments/build_v19_layout.py --cube-double-dataset "$DATA" \
  --primitives "$V/primitives/primitives.npz" --task 1 --primitive-fraction 0.10 --seed 0 \
  --transplant-penalty 10.5 --memory-cap-bytes "$CAP_BYTES" --stage S2-premeasure-task1 \
  --out "$V/premeasure/task1_v2" 2>&1 | tee "$V/logs/S2-premeasure.time.log"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" experiments/estimate_v19_layout_memory.py --premeasure "$V/premeasure/task1_v2" \
  --memory-cap-bytes "$CAP_BYTES" --out "$V/premeasure/task1_v2/memory_estimate.json" \
  2>&1 | tee "$V/logs/S2-memory-estimate.time.log"
GATE=$($PY -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["gate_passed"]).lower())' \
  "$V/premeasure/task1_v2/memory_estimate.json")
test "$GATE" = true
```

Only if that gate passes, run task 1 and task 2 as separate processes. Each
artifact NPZ contains only finite `state_indices` and matching `C_layout`;
the JSON sidecar contains the integer cell vocabularies and codec metadata.

```bash
set -euo pipefail
cd "$ROOT"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" experiments/build_v19_layout.py --cube-double-dataset "$DATA" \
  --primitives "$V/primitives/primitives.npz" --task 1 --seed 0 --primitive-fraction 1 \
  --transplant-penalty 10.5 --memory-cap-bytes "$CAP_BYTES" --stage S2-full-task1 \
  --out "$V/layout/task1" 2>&1 | tee "$V/logs/S2-task1.time.log"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" experiments/build_v19_layout.py --cube-double-dataset "$DATA" \
  --primitives "$V/primitives/primitives.npz" --task 2 --seed 0 --primitive-fraction 1 \
  --transplant-penalty 10.5 --memory-cap-bytes "$CAP_BYTES" --stage S2-full-task2 \
  --out "$V/layout/task2" 2>&1 | tee "$V/logs/S2-task2.time.log"
```

Stop if either task has zero goal-reachable layouts. If the premeasure
extrapolation exceeds the 70% gate, stop the v1.9 workflow at S2 and report it.
```

## 3. S3 — G2″ open-loop transplantation audit

The audit samples 200 primitives, 100 per cube, with seed 0. It replays each
sequence from archived qpos/qvel both in the recorded context and with the
other cube moved to a random safe table position. Stop if the script exits
nonzero or `gate_passed` is false.

The audit materializes each primitive NPZ member once, loads only the sampled
primitive rows, and appends each same-context/transplanted-context result to
`g2_replay_audit.rows.jsonl` as it completes. The summary JSON is written after
all 200 pairs finish. Exit status 2 means the audit completed and the G2″ gate
failed; in that case stop before S4.

```bash
set -euo pipefail
cd "$ROOT"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  env MUJOCO_GL=egl "$PY" experiments/v19_replay_audit.py \
  --cube-double-dataset "$DATA" --primitives "$V/primitives/primitives.npz" \
  --sample-count 200 --seed 0 --memory-cap-bytes "$CAP_BYTES" --out "$V/g2_replay_audit.json" \
  2>&1 | tee "$V/logs/S3-g2.time.log"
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
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" experiments/build_v19_graph.py --cube-double-dataset "$DATA" \
  --primitives "$V/primitives/primitives.npz" \
  --layout-graph "$V/layout/task1" --reference-graph "$V18/graphs/task1" --task 1 \
  --gamma 0.99 --transplant-penalty 10.5 --memory-cap-bytes "$CAP_BYTES" --out "$V/graphs/task1" \
  2>&1 | tee "$V/logs/S4-graph-task1.time.log"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" experiments/build_v19_graph.py --cube-double-dataset "$DATA" \
  --primitives "$V/primitives/primitives.npz" \
  --layout-graph "$V/layout/task2" --reference-graph "$V18/graphs/task2" --task 2 \
  --gamma 0.99 --transplant-penalty 10.5 --memory-cap-bytes "$CAP_BYTES" --out "$V/graphs/task2" \
  2>&1 | tee "$V/logs/S4-graph-task2.time.log"

TASK1_TD="$V18/runs/QC_td/task1/seed0/qc/v18b-cube-t1-qc-td-s0/cube-double-play-singletask-task1-v0/sd00020261114_121009"
TASK2_TD="$V18/runs/QC_td/task2/seed0/qc/v18b-cube-t2-qc-td-s0/cube-double-play-singletask-task2-v0/sd00020261114_134342"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  env PYTHONPATH="$ROOT:$ROOT/third_party/qc" MUJOCO_GL=egl WANDB_MODE=offline \
  "$PY" experiments/v19_diagnostics.py --cube-double-dataset "$DATA" \
    --graph-root "$V/graphs" --checkpoint "$STATE" \
    --task1-td-run "$TASK1_TD" --task2-td-run "$TASK2_TD" \
    --episodes 50 --memory-cap-bytes "$CAP_BYTES" --out "$V/g4_diagnostics.json" \
    2>&1 | tee "$V/logs/S4-g4.time.log"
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
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  env MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH="$ROOT:$ROOT/third_party/qc" "$PY" experiments/v19_run_with_watch.py \
    --stage "S5-QC-graph-task${TASK}" --memory-cap-bytes "$CAP_BYTES" \
    --abort-json "$V/runs/QC_graph/task${TASK}/seed0/memory_abort.json" -- \
    "$PY" main.py \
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
    --save_dir="$V/runs/QC_graph/task${TASK}/seed0" \
    2>&1 | tee "$V/logs/S5-qc-task${TASK}.time.log"
done
```

## 9. v1.9e — robot-conditioned stationary potentials and task-1 QC run

This continuation writes only under `v19e/`. It reuses the fixed 40k robot
dθ checkpoint, v1.8b node graphs, v1.9 primitives, and v1.9d height-aware
layout costs. The old v1.9d graphs and targets remain unchanged. D5 is measured
before and after the change; QC graph task 1 runs once regardless of those
measurements. All stages run sequentially in separate `systemd-run` scopes,
with `MemoryMax=min(40% of MemAvailable, 12 GiB)`, a 1-second RSS watchdog,
and `/usr/bin/time -v`. QC also disables XLA client preallocation.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
V=$ROOT/outputs/cube-double-play/v19
VE=$V/v19e
V18=$ROOT/outputs/cube-double-play/v18/v18b
VD=$V/v19d
STATE=$ROOT/outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000
PRIM=$V/primitives/primitives.npz
mkdir -p "$VE/logs"
free -g | tee "$VE/free_before_v19e.txt"
AVAILABLE_KB=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
CAP_BYTES=$("$PY" -c 'import sys; a=int(sys.argv[1])*1024; print(min(int(a*.40),12*1024**3))' "$AVAILABLE_KB")
printf 'MemAvailable_kB=%s MemoryMax_bytes=%s MemoryMax_GiB=%.3f\n' \
  "$AVAILABLE_KB" "$CAP_BYTES" "$((CAP_BYTES / 1073741824))" | tee "$VE/memory_cap.txt"
```

Measure the old graph's D5 values for task 1 and task 2 without training.

```bash
set -euo pipefail
for TASK in 1 2; do
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    "$PY" "$ROOT/experiments/v19e_diagnostics.py" \
      --cube-double-dataset "$DATA" --graph-root "$VD/graphs" --task "$TASK" \
      --memory-cap-bytes "$CAP_BYTES" --out "$VE/d5_before_task${TASK}.json" \
      2>&1 | tee "$VE/logs/D5-before-task${TASK}.time.log"
done
```

Build robot-conditioned potentials and reset-start costs for each task in its
own process. The builder limits each source node to the 16 applicable
primitives with smallest `T_manip + 10.5 + C_layout(L′)`, predicts only
`dθ≤80` candidates, and flushes pair distances to a memory-mapped NPY file in
65,536-pair batches. Nodes without a qualifying pair receive the prior
`C_layout + 10.5` fallback when that layout has finite cost.

```bash
set -euo pipefail
for TASK in 1 2; do
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    "$PY" "$ROOT/experiments/v19e_potential.py" \
      --cube-double-dataset "$DATA" --primitives "$PRIM" \
      --layout-graph "$VD/layout/task${TASK}" \
      --reference-graph "$V18/graphs/task${TASK}" --checkpoint "$STATE" \
      --task "$TASK" --memory-cap-bytes "$CAP_BYTES" --out "$VE/potentials/task${TASK}" \
      2>&1 | tee "$VE/logs/potential-task${TASK}.time.log"
done
```

Resolve the unchanged v1.8b node graphs with those potentials. Use each task's
gamma selected from its 50 reset-start costs in `potential_diagnostics.json`.

```bash
set -euo pipefail
for TASK in 1 2; do
  POTENTIALS="$VE/potentials/task${TASK}"
  GAMMA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["C_start"]["gamma_rule"]["selected"])' \
    "$POTENTIALS/potential_diagnostics.json")
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    "$PY" "$ROOT/experiments/build_v19e_graph.py" \
      --cube-double-dataset "$DATA" --reference-graph "$V18/graphs/task${TASK}" \
      --layout-potential "$POTENTIALS/layout_potential.npz" --task "$TASK" \
      --gamma "$GAMMA" --transplant-penalty 10.5 \
      --memory-cap-bytes "$CAP_BYTES" --out "$VE/graphs/task${TASK}" \
      2>&1 | tee "$VE/logs/graph-task${TASK}.time.log"
done
```

Measure post-change D5, then validate both graph hashes and target dataset IDs,
graph hashes, row counts, and loss masks. The shortest task-1 start route in
the potential report records the selected first primitive and the following
`C_layout` route.

```bash
set -euo pipefail
for TASK in 1 2; do
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    "$PY" "$ROOT/experiments/v19e_diagnostics.py" \
      --cube-double-dataset "$DATA" --graph-root "$VE/graphs" --task "$TASK" \
      --memory-cap-bytes "$CAP_BYTES" --out "$VE/d5_after_task${TASK}.json" \
      2>&1 | tee "$VE/logs/D5-after-task${TASK}.time.log"
done
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" "$ROOT/experiments/validate_v19d_artifacts.py" \
    --graph-root "$VE/graphs" --memory-cap-bytes "$CAP_BYTES" \
    --out "$VE/target_validation.json" \
    2>&1 | tee "$VE/logs/target-validation.time.log"
```

Run exactly one QC graph job: task 1, seed 0, 300k updates. It uses the gamma
selected for task 1, 25k-step evaluations, 50 episodes, and best-of-32.

```bash
set -euo pipefail
cd "$ROOT/third_party/qc"
TASK=1
ENV=cube-double-play-singletask-task1-v0
TARGET="$VE/graphs/task1"
POTENTIALS="$VE/potentials/task1"
DATASET_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["dataset_id"])' "$TARGET/targets.json")
GAMMA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["C_start"]["gamma_rule"]["selected"])' "$POTENTIALS/potential_diagnostics.json")
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  env MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda \
      XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage S5-QC-graph-task1 --memory-cap-bytes "$CAP_BYTES" \
    --abort-json "$VE/runs/QC_graph/task1/seed0/memory_abort.json" -- \
    /usr/bin/time -v "$PY" main.py \
      --run_group=v19e-cube-t1-qc-graph-s0 \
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
      --save_dir="$VE/runs/QC_graph/task1/seed0" \
      2>&1 | tee "$VE/logs/QC-graph-task1.time.log"
```

## 6. v1.9b — expanded transplant path audit and layout rebuild

This continuation includes the complete recorded gripper XY approach in the
non-interference path. The old v1.9 outputs remain untouched. Each command is
a separate capped process. The three G2″ audits use seed 1 and 100 primitives
per cube; select the smallest radius whose transplanted/same-context success
ratio is at least 0.9. If all three fail, use 6 cm and report the G2″ failure
without treating it as a stop gate. G4 remains a hard gate.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
V=$ROOT/outputs/cube-double-play/v19
VB=$V/v19b
PRIM=$V/primitives/primitives.npz
ROWS=$V/g2_replay_audit.rows.jsonl
mkdir -p "$VB/logs"
free -g | tee "$VB/free_before_resume.txt"
AVAILABLE_KB=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
CAP_BYTES=$($PY -c 'import sys; a=int(sys.argv[1])*1024; print(min(int(a*.40),12*1024**3))' "$AVAILABLE_KB")
printf 'MemAvailable_kB=%s MemoryMax_bytes=%s\n' "$AVAILABLE_KB" "$CAP_BYTES" | tee "$VB/memory_cap.txt"
```

Historical failure analysis and three independent radius audits:

```bash
set -euo pipefail
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" env MUJOCO_GL=egl "$PY" "$ROOT/experiments/v19_g2_revision.py" analyze \
  --cube-double-dataset "$DATA" --primitives "$PRIM" --rows "$ROWS" \
  --memory-cap-bytes "$CAP_BYTES" --out "$VB/g2_failure_analysis.json" \
  2>&1 | tee "$VB/logs/g2_failure_analysis.time.log"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" env MUJOCO_GL=egl "$PY" "$ROOT/experiments/v19_g2_revision.py" audit \
  --cube-double-dataset "$DATA" --primitives "$PRIM" --radius-cm 6 --seed 1 --count-per-cube 100 \
  --memory-cap-bytes "$CAP_BYTES" --out "$VB/g2_r6cm.json" 2>&1 | tee "$VB/logs/g2_r6cm.time.log"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" env MUJOCO_GL=egl "$PY" "$ROOT/experiments/v19_g2_revision.py" audit \
  --cube-double-dataset "$DATA" --primitives "$PRIM" --radius-cm 8 --seed 1 --count-per-cube 100 \
  --memory-cap-bytes "$CAP_BYTES" --out "$VB/g2_r8cm.json" 2>&1 | tee "$VB/logs/g2_r8cm.time.log"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" env MUJOCO_GL=egl "$PY" "$ROOT/experiments/v19_g2_revision.py" audit \
  --cube-double-dataset "$DATA" --primitives "$PRIM" --radius-cm 10 --seed 1 --count-per-cube 100 \
  --memory-cap-bytes "$CAP_BYTES" --out "$VB/g2_r10cm.json" 2>&1 | tee "$VB/logs/g2_r10cm.time.log"
```

If all three radii fail, set `R=6` and continue with G2″ marked report-only.
Re-run the 10% task-1 premeasure with the expanded path; do not run full S2
unless the extrapolation is at most 70% of `CAP_BYTES`.

```bash
set -euo pipefail
R=6
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" "$PY" "$ROOT/experiments/build_v19_layout.py" \
  --cube-double-dataset "$DATA" --primitives "$PRIM" --task 1 --primitive-fraction 0.10 --seed 0 \
  --transplant-penalty 10.5 --include-effector-path --clearance-m 0.06 \
  --memory-cap-bytes "$CAP_BYTES" --stage S2b-premeasure-task1 \
  --out "$VB/premeasure_r${R}cm/task1" 2>&1 | tee "$VB/logs/S2b-premeasure.time.log"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" "$PY" "$ROOT/experiments/estimate_v19_layout_memory.py" \
  --premeasure "$VB/premeasure_r${R}cm/task1" --memory-cap-bytes "$CAP_BYTES" \
  --out "$VB/premeasure_r${R}cm/task1/memory_estimate.json" 2>&1 | tee "$VB/logs/S2b-estimate.time.log"
test "$("$PY" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["gate_passed"]).lower())' "$VB/premeasure_r${R}cm/task1/memory_estimate.json")" = true
for TASK in 1 2; do
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" "$PY" "$ROOT/experiments/build_v19_layout.py" \
    --cube-double-dataset "$DATA" --primitives "$PRIM" --task "$TASK" --seed 0 --primitive-fraction 1 \
    --transplant-penalty 10.5 --include-effector-path --clearance-m 0.06 \
    --memory-cap-bytes "$CAP_BYTES" --stage "S2b-full-task${TASK}" \
    --out "$V/layout_r${R}cm/task${TASK}" 2>&1 | tee "$VB/logs/S2b-task${TASK}.time.log"
done
```

Use `layout_r6cm` as the S4 layout root and write the v1.9b combined graphs to
`$VB/graphs/` (preserving the original `$V/graphs/`). G4 matches the pair of
upper-layer XY grid cells first, then selects the nearest normalized robot
window as in v1.8c D1; it does not require an exact support/contact tuple.
Re-run the existing G4 diagnostics against `$VB/graphs/`. S5 QC graph runs are
permitted only when the corrected G4 gate passes. Keep one process at a time,
retain the 5-second RSS watchdog and `/usr/bin/time -v` records, and set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` for QC.

```bash
set -euo pipefail
for TASK in 1 2; do
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" "$PY" "$ROOT/experiments/build_v19_graph.py" \
    --cube-double-dataset "$DATA" --primitives "$PRIM" \
    --layout-graph "$V/layout_r6cm/task${TASK}" --reference-graph "$V18/graphs/task${TASK}" --task "$TASK" \
    --gamma 0.99 --transplant-penalty 10.5 --memory-cap-bytes "$CAP_BYTES" --out "$VB/graphs/task${TASK}" \
    2>&1 | tee "$VB/logs/S4b-graph-task${TASK}.time.log"
done
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  env PYTHONPATH="$ROOT:$ROOT/third_party/qc" MUJOCO_GL=egl WANDB_MODE=offline \
  "$PY" "$ROOT/experiments/v19_diagnostics.py" --cube-double-dataset "$DATA" \
    --graph-root "$VB/graphs" --checkpoint "$STATE" \
    --task1-td-run "$TASK1_TD" --task2-td-run "$TASK2_TD" \
    --episodes 50 --memory-cap-bytes "$CAP_BYTES" --out "$VB/g4_diagnostics.json" \
    2>&1 | tee "$VB/logs/S4b-g4.time.log"
```

If the corrected G4 result passes, the S5 commands in section 5 use
`TARGET="$VB/graphs/task${TASK}"` and save to
`"$VB/runs/QC_graph/task${TASK}/seed0"`. Otherwise stop without launching QC.

## 7. v1.9c — potential coverage, direct layout starts, and 1 mm control

This continuation preserves all v1.9b outputs. It reuses the fixed 40k dθ
checkpoint, the v1.8b node graphs, primitives, and `layout_r6cm`. Every command
runs alone under the current `min(40% of MemAvailable, 12 GiB)` process cap,
`/usr/bin/time -v`, and a 1-second recursive RSS watchdog. The v1.9c graph
builder seeds release-event nodes as before and additionally seeds every graph
node whose trailing five-frame window is contact-free, both cubes move less
than 1 cm, and both cubes are table-supported or stacked. Reset starts are
scored directly in the layout graph; the old node-match statistic is retained
as a comparison. QC starts only if the direct-start G4 passes.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
V=$ROOT/outputs/cube-double-play/v19
VB=$V/v19b
VC=$V/v19c
V18=$ROOT/outputs/cube-double-play/v18/v18b
STATE=$ROOT/outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000
PRIM=$V/primitives/primitives.npz
mkdir -p "$VC/logs"
free -g | tee "$VC/free_before_v19c.txt"
AVAILABLE_KB=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
CAP_BYTES=$($PY -c 'import sys; a=int(sys.argv[1])*1024; print(min(int(a*.40),12*1024**3))' "$AVAILABLE_KB")
printf 'MemAvailable_kB=%s MemoryMax_bytes=%s\n' "$AVAILABLE_KB" "$CAP_BYTES" | tee "$VC/memory_cap.txt"
```

Add stationary-node potentials to the unchanged `layout_r6cm` layouts and
re-solve each v1.8b graph independently:

```bash
set -euo pipefail
cd /home/url/graphcritic
for TASK in 1 2; do
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    "$PY" experiments/build_v19_graph.py --cube-double-dataset "$DATA" \
    --primitives "$PRIM" --layout-graph "$V/layout_r6cm/task${TASK}" \
    --reference-graph "$V18/graphs/task${TASK}" --task "$TASK" \
    --gamma 0.99 --transplant-penalty 10.5 --potential-scope release+stationary \
    --memory-cap-bytes "$CAP_BYTES" --out "$VC/graphs/task${TASK}" \
    2>&1 | tee "$VC/logs/S1-graph-task${TASK}.time.log"
done
```

Measure direct reset-layout costs and retain the previous node-match result for
comparison. The script uses the existing v18b QC TD checkpoints only as fixed
success-step references (64 frames for task 1, 140 for task 2); it does not
restore or evaluate those policies.

```bash
set -euo pipefail
TASK1_TD="$V18/runs/QC_td/task1/seed0/qc/v18b-cube-t1-qc-td-s0/cube-double-play-singletask-task1-v0/sd00020261114_121009"
TASK2_TD="$V18/runs/QC_td/task2/seed0/qc/v18b-cube-t2-qc-td-s0/cube-double-play-singletask-task2-v0/sd00020261114_134342"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  env PYTHONPATH="$ROOT:$ROOT/third_party/qc" MUJOCO_GL=egl \
  "$PY" experiments/v19c_diagnostics.py --cube-double-dataset "$DATA" \
    --graph-root "$VC/graphs" --layout-root "$V/layout_r6cm" \
    --old-match-graph-root "$VB/graphs" --checkpoint "$STATE" --episodes 50 \
    --memory-cap-bytes "$CAP_BYTES" --out "$VC/g4_direct_starts.json" \
    2>&1 | tee "$VC/logs/S2-direct-starts.time.log"
```

Run the fixed seed-1 100-per-cube sample's 1 mm context control. Same-context
and r=6 cm transplanted rows are reused from the v1.9b audit; this command
executes only the additional 1 mm replays.

```bash
set -euo pipefail
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" env MUJOCO_GL=egl \
  "$PY" experiments/v19c_g2_control.py --cube-double-dataset "$DATA" \
    --primitives "$PRIM" --historical-rows "$VB/g2_r6cm.rows.jsonl" --seed 1 \
    --memory-cap-bytes "$CAP_BYTES" --out "$VC/g2_one_mm_control.json" \
    2>&1 | tee "$VC/logs/S3-g2-one-mm.time.log"
```

Run the two QC graph jobs sequentially only when `g4_direct_starts.json`
contains `G4_passed=true`. Each task uses its own γ selected by the prescribed
`exp(-1/C_start,p50)` rule and matching agent/environment discount.

```bash
set -euo pipefail
test "$("$PY" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["G4_passed"]).lower())' "$VC/g4_direct_starts.json")" = true
cd "$ROOT/third_party/qc"
for TASK in 1 2; do
  ENV="cube-double-play-singletask-task${TASK}-v0"
  TARGET="$VC/graphs/task${TASK}"
  DATASET_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["dataset_id"])' "$TARGET/targets.json")
  GAMMA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["tasks"][sys.argv[2]]["gamma_rule"]["selected"])' "$VC/g4_direct_starts.json" "$TASK")
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    env MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
    "$PY" experiments/v19_run_with_watch.py --stage "S4-QC-graph-task${TASK}" \
      --memory-cap-bytes "$CAP_BYTES" --abort-json "$VC/runs/QC_graph/task${TASK}/seed0/memory_abort.json" -- \
      "$PY" main.py --run_group="v19c-cube-t${TASK}-qc-graph-s0" \
      --agent.actor_type=best-of-n --agent.actor_num_samples=32 \
      --agent.action_chunking=True --agent.critic_mode=graph \
      --agent.graph_target_kind=discounted --agent.graph_target_unit=steps \
      --agent.graph_target_gamma="$GAMMA" --agent.discount="$GAMMA" \
      --agent.alpha=100 --agent.batch_size=256 --agent.lr=0.0003 \
      --agent.num_qs=2 --agent.layer_norm=True --agent.q_agg=mean \
      --env_name="$ENV" --ogbench_dataset_path="$DATA" --sparse=False \
      --discount="$GAMMA" --horizon_length=5 --offline_steps=300000 --online_steps=0 \
      --eval_interval=25000 --eval_episodes=50 --save_interval=25000 --seed=0 \
      --graph_targets="$TARGET/targets.npz" --graph_dataset_id="$DATASET_ID" \
      --save_dir="$VC/runs/QC_graph/task${TASK}/seed0" \
      2>&1 | tee "$VC/logs/S4-qc-task${TASK}.time.log"
done
```

## 8. v1.9d — height-aware non-interference and two QC runs

This continuation writes only under `v19d/`. It reuses the fixed r40k robot
distance model, v1.8b node graphs, v1.9 primitive set, and v1.9b seed-1 replay
sample. Every stage is a separate process under `MemoryMax`, an internal
one-second RSS watchdog where supported, and `/usr/bin/time -v`. Run stages
sequentially. Unlike v1.9c, G4 is report-only and does not gate the two QC runs.

The height-aware low-frame predicate is
`(moved_cube_bottom < other_cube_top + 2 cm) OR (effector_z < other_cube_top + 4 cm)`.
Only the cube and gripper XY points from low frames populate the non-interference
bitset. Full paths remain in use for destination and stacking checks.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
V=$ROOT/outputs/cube-double-play/v19
VD=$V/v19d
VB=$V/v19b
VC=$V/v19c
V18=$ROOT/outputs/cube-double-play/v18/v18b
STATE=$ROOT/outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000
PRIM=$V/primitives/primitives.npz
mkdir -p "$VD/logs"
free -g | tee "$VD/free_before_v19d.txt"
AVAILABLE_KB=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
CAP_BYTES=$("$PY" -c 'import sys; a=int(sys.argv[1])*1024; print(min(int(a*.40),12*1024**3))' "$AVAILABLE_KB")
printf 'MemAvailable_kB=%s MemoryMax_bytes=%s\n' "$AVAILABLE_KB" "$CAP_BYTES" | tee "$VD/memory_cap.txt"
```

Recheck the existing fixed seed-1 same-context/1 mm records and run the new
height-aware transplant context. The script emits context-level and per-cube
summaries and one row per primitive.

```bash
set -euo pipefail
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" env MUJOCO_GL=egl \
  "$PY" experiments/v19d_g2_audit.py --cube-double-dataset "$DATA" \
    --primitives "$PRIM" --historical-rows "$VB/g2_r6cm.rows.jsonl" \
    --one-mm-rows "$VC/g2_one_mm_control.rows.jsonl" --seed 1 --count-per-cube 100 \
    --memory-cap-bytes "$CAP_BYTES" --out "$VD/g2_height_aware.json" \
    2>&1 | tee "$VD/logs/g2_height_aware.time.log"
```

Rebuild the two layout costs with the height-aware bitsets. Each task runs in a
fresh process. Existing `layout_r6cm` and v1.9c artifacts remain unchanged.

```bash
set -euo pipefail
for TASK in 1 2; do
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    "$PY" experiments/build_v19_layout.py --cube-double-dataset "$DATA" \
      --primitives "$PRIM" --task "$TASK" --seed 0 --primitive-fraction 1 \
      --transplant-penalty 10.5 --include-effector-path --height-aware-noninterference \
      --clearance-m 0.06 --memory-cap-bytes "$CAP_BYTES" --stage "S2d-layout-task${TASK}" \
      --out "$VD/layout/task${TASK}" 2>&1 | tee "$VD/logs/S2-layout-task${TASK}.time.log"
done
```

Seed every contact-free stationary graph node with `C_layout + 10.5`, then
solve the combined graph against each unchanged v1.8b node graph. The direct
start diagnostics rewrite each graph's QC target using the specified gamma
choice. G4 is informational in v1.9d.

```bash
set -euo pipefail
for TASK in 1 2; do
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    "$PY" experiments/build_v19_graph.py --cube-double-dataset "$DATA" \
      --primitives "$PRIM" --layout-graph "$VD/layout/task${TASK}" \
      --reference-graph "$V18/graphs/task${TASK}" --task "$TASK" \
      --gamma 0.99 --transplant-penalty 10.5 --potential-scope release+stationary \
      --memory-cap-bytes "$CAP_BYTES" --out "$VD/graphs/task${TASK}" \
      2>&1 | tee "$VD/logs/S3-graph-task${TASK}.time.log"
done

/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  env PYTHONPATH="$ROOT:$ROOT/third_party/qc" MUJOCO_GL=egl \
  "$PY" experiments/v19c_diagnostics.py --cube-double-dataset "$DATA" \
    --graph-root "$VD/graphs" --layout-root "$VD/layout" \
    --old-match-graph-root "$VB/graphs" --checkpoint "$STATE" --episodes 50 \
    --memory-cap-bytes "$CAP_BYTES" --report-only --out "$VD/g4_direct_starts.json" \
    2>&1 | tee "$VD/logs/S4-start-costs-targets.time.log"
```

The G4 diagnostic exits with status 2 when its informational gate is false.
That status is expected to be recorded, and QC still proceeds. Recover the
shortest task-1 start route from the saved layout costs and validate both graph
hashes and targets before training.

```bash
set -euo pipefail
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" experiments/v19d_route_diagnostic.py --cube-double-dataset "$DATA" \
    --primitives "$PRIM" --layout-graph "$VD/layout/task1" --task 1 --seed 0 \
    --memory-cap-bytes "$CAP_BYTES" --out "$VD/task1_start_route.json" \
    2>&1 | tee "$VD/logs/S4-task1-route.time.log"
/usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
  "$PY" experiments/validate_v19d_artifacts.py --graph-root "$VD/graphs" \
    --memory-cap-bytes "$CAP_BYTES" --out "$VD/target_validation.json" \
    2>&1 | tee "$VD/logs/S4-target-validation.time.log"
```

Run QC graph task 1 and task 2 sequentially, regardless of the G4 result. Each
uses its task-specific gamma and target dataset ID. The recursive watcher polls
all descendants every second; the inner `time` command records the training
process's maximum RSS and elapsed time.

```bash
set -euo pipefail
cd "$ROOT/third_party/qc"
for TASK in 1 2; do
  ENV="cube-double-play-singletask-task${TASK}-v0"
  TARGET="$VD/graphs/task${TASK}"
  DATASET_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["dataset_id"])' "$TARGET/targets.json")
  GAMMA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["tasks"][sys.argv[2]]["gamma_rule"]["selected"])' "$VD/g4_direct_starts.json" "$TASK")
  /usr/bin/time -v systemd-run --user --scope -p "MemoryMax=$CAP_BYTES" \
    env MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda \
      XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
    "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage "S5-QC-graph-task${TASK}" \
      --memory-cap-bytes "$CAP_BYTES" --abort-json "$VD/runs/QC_graph/task${TASK}/seed0/memory_abort.json" -- \
      /usr/bin/time -v "$PY" main.py --run_group="v19d-cube-t${TASK}-qc-graph-s0" \
      --agent.actor_type=best-of-n --agent.actor_num_samples=32 \
      --agent.action_chunking=True --agent.critic_mode=graph \
      --agent.graph_target_kind=discounted --agent.graph_target_unit=steps \
      --agent.graph_target_gamma="$GAMMA" --agent.discount="$GAMMA" \
      --agent.alpha=100 --agent.batch_size=256 --agent.lr=0.0003 \
      --agent.num_qs=2 --agent.layer_norm=True --agent.q_agg=mean \
      --env_name="$ENV" --ogbench_dataset_path="$DATA" --sparse=False \
      --discount="$GAMMA" --horizon_length=5 --offline_steps=300000 --online_steps=0 \
      --eval_interval=25000 --eval_episodes=50 --save_interval=25000 --seed=0 \
      --graph_targets="$TARGET/targets.npz" --graph_dataset_id="$DATASET_ID" \
      --save_dir="$VD/runs/QC_graph/task${TASK}/seed0" \
      2>&1 | tee "$VD/logs/S5-qc-task${TASK}.time.log"
done
```
