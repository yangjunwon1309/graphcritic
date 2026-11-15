# Graph Critic v2.0b — robomimic MH continuation

This continuation writes only to `outputs/robomimic/{can,square}_mh/v20b/`.
It preserves all v2.0 artifacts. Can runs through S1–S3 before Square starts
S1–S3. A task with fewer than 95% usable grasps under both approved event
definitions stops at S1. S4 runs only for tasks passing G1.

## Stage wrapper

Run each stage in its own user systemd scope. Before each process, the helper
records `MemTotal` and `MemAvailable` and computes
`MemoryMax=min(40% × MemAvailable, 12 GiB)`. The process RSS watcher polls every
second and stops it above 80% of the cap. `/usr/bin/time -v` captures peak RSS.
Do not run stages concurrently.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
cd "$ROOT"

run_stage() {
  local task="$1" stage="$2"
  local V="$ROOT/outputs/robomimic/${task}_mh/v20b"
  mkdir -p "$V/logs"
  free -g | tee "$V/logs/free_before_${stage}.txt"
  local CAP_BYTES
  CAP_BYTES=$("$PY" experiments/v20_memory.py --record "$V/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${CAP_BYTES}B" \
    /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
      XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
      "$PY" experiments/v19_run_with_watch.py \
        --stage "v20b-${task}-${stage}" --memory-cap-bytes "$CAP_BYTES" \
        --abort-json "$V/memory_abort_${stage}.json" -- \
        "$PY" experiments/v20b_diagnostics.py \
          --stage "$stage" --task "$task" --memory-cap-bytes "$CAP_BYTES" \
      2>&1 | tee "$V/logs/${stage}.time.log"
}

run_stage can s1
# Continue Can S2/S3 only when s1.json says gate_passed=true.
```

## S1 decisions

S1 checks exact QC transition-row alignment. The former simulator pose replay
is not run. Direct observation checks use object pose `[0:7]`, object-to-EEF
relative position `[7:10]`, and relative quaternion `[10:14]` within the
14-dimensional object block. Gripper opening is `q0-q1`. The script records
both A and B grasp detection, event ordering for every demo, and twelve
per-frame CSV traces (four demos per worker skill, RNG seed 0). A is selected
when its event-predicate coverage is at least 95%; otherwise B is selected.
Usable pre-grasp primitives are reported separately because a detected event
near the beginning of a demo may not leave enough history for `pre_p`. Stop if
the selected predicate coverage is below 95% or QC row alignment fails.

## S2–S3 and training

After S1 passes, build V2 physical-time and V1 learned-`dθ` graphs and targets,
using a seed-0 10% holdout of better demonstrations. V1 trains the v0.8 QRL +
IQE quasimetric for 20k updates on five-frame windows of EEF xyz, 6D rotation,
and gripper opening; F3 is report-only. Evaluate G1 on the held-out better
demos. Select V1 if both pass; otherwise select the sole passing variant.
If neither passes, do not train policies for that task. Continue with the next
task only after Can S1–S3 completes.

For any task passing G1, run the QC TD and selected QC graph agents
sequentially with seed 0, 300k updates, 25k evaluation/checkpoint intervals,
50 evaluation episodes, five-step chunks, batch 256, and best-of-32. Evaluate
the shared flow-BC actor in the same run. QC defaults and reward settings are
recorded from each saved config.
