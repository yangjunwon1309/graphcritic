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
