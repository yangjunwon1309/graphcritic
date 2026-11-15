# Runbook — Graph Critic v1.9f diagnostics

No training is performed. Run each command separately and wait for it to exit
before starting the next stage. Each process uses a fresh `MemoryMax` derived
from 40% of current `MemAvailable` (capped at 12 GiB), the script's 1-second
RSS watchdog, and `/usr/bin/time -v`.

```bash
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
V=$ROOT/outputs/cube-double-play/v19/v19f
D=$ROOT/outputs/cube-double-play/v19
DATA=/home/url/.ogbench/data/cube-double-play-v0.npz
G=$D/v19e/runs/QC_graph/task1/seed0/qc/v19e-cube-t1-qc-graph-s0/cube-double-play-singletask-task1-v0/sd00020261115_140100
T=$ROOT/outputs/cube-double-play/v18/v18b/runs/QC_td/task1/seed0/qc/v18b-cube-t1-qc-td-s0/cube-double-play-singletask-task1-v0/sd00020261114_121009
export MUJOCO_GL=egl WANDB_MODE=offline JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$ROOT:$ROOT/third_party/qc"
mkdir -p "$V/logs" "$V/eval/G" "$V/eval/T"
run_stage() {
  local name=$1; shift
  local cap_bytes
  cap_bytes=$($PY -c 'from pathlib import Path; m=int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")))*1024; print(min(m*40//100, 12*1024**3))')
  systemd-run --user --scope -p MemoryMax=${cap_bytes}B /usr/bin/time -v -o "$V/logs/${name}.time.txt" \
    "$PY" experiments/v19f_diagnostics.py "$@" --memory-cap-bytes="$cap_bytes"
}

run_stage G-eval --mode=evaluate --label=G --run-dir="$G" \
  --dataset="$DATA" --out="$V/eval/G/evaluation.json"
run_stage T-eval --mode=evaluate --label=T --run-dir="$T" \
  --dataset="$DATA" --out="$V/eval/T/evaluation.json"

run_stage trajectory-C --mode=trajectory --rollouts="$V/eval/T/rollouts.npz" \
  --dataset="$DATA" --graph-dir="$D/v19e/graphs/task1" --layout-dir="$D/v19d/layout/task1" \
  --primitives="$D/primitives/primitives.npz" \
  --dtheta-checkpoint="$ROOT/outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000" \
  --out="$V/trajectory_C.json"

run_stage candidate-ranking --mode=ranking --g-run-dir="$G" --t-run-dir="$T" \
  --g-rollouts="$V/eval/G/rollouts.npz" --t-rollouts="$V/eval/T/rollouts.npz" \
  --dataset="$DATA" --out="$V/candidate_ranking.json"
```

The `evaluate` outputs include every episode's per-step observation, qpos,
qvel, contact flag, cube positions, effector position, phase labels, and
classification. `trajectory_C.json` stores per-episode sampled C(t) values.
`candidate_ranking.json` is updated after each selected state so completed
state results remain available if the stage is interrupted.
