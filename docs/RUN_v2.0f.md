# v2.0f robomimic MH runbook

Run from `/home/url/graphcritic`. The corrected object world pose is
`obs[16:19]` plus `obs[19:23]` (raw HDF5 `object[7:14]`). The pose-validation
stage chooses and records the stored quaternion order; all later graph stages
convert it to xyzw internally. Frame 0 is excluded from movement, stationary
node, and V2-rate calculations, while remaining in the demonstration chains
and own-demo costs.

Before every process, record `free -g`, verify root/QC/FQL/DQC are clean, and
derive `MemoryMax=min(40% × MemAvailable, 12 GiB)`. Run one process at a time
inside its own `systemd-run --user --scope`, with the one-second process-tree
watcher and `/usr/bin/time -v`; set `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
The v2.0f entry point also runs its one-second RSS watcher.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
cd "$ROOT"

run_stage() {
  local task="$1" stage="$2" variant="${3:-}"
  local V="$ROOT/outputs/robomimic/${task}_mh/v20f"
  mkdir -p "$V/logs"
  git -C "$ROOT" status -sb
  git -C "$ROOT/third_party/qc" status -sb
  git -C "$ROOT/third_party/fql" status -sb
  git -C "$ROOT/third_party/dqc" status -sb
  free -g | tee -a "$V/logs/free_before_${stage}${variant:+_${variant}}.txt"
  local CAP_BYTES
  CAP_BYTES=$("$PY" experiments/v20_memory.py --record "$V/logs/memory_caps.jsonl" --print-cap)
  local ARGS=("$stage" --task "$task" --memory-cap-bytes "$CAP_BYTES"
    --abort-json "$V/logs/memory_abort_${stage}${variant:+_${variant}}.json")
  if [[ -n "$variant" ]]; then ARGS+=(--variant "$variant"); fi
  systemd-run --user --scope -p "MemoryMax=${CAP_BYTES}B" \
    /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
    "$PY" experiments/v19_run_with_watch.py \
      --stage "v20f-${task}-${stage}${variant:+-${variant}}" \
      --memory-cap-bytes "$CAP_BYTES" \
      --abort-json "$V/logs/memory_abort_${stage}${variant:+_${variant}}_wrapper.json" -- \
      "$PY" experiments/v20f_diagnostics.py "${ARGS[@]}" \
    > "$V/logs/${stage}${variant:+_${variant}}.time.log" 2>&1
}

# For each task in order, stop immediately on a nonzero gate stage:
# Can: pose validation -> S1 -> dtheta -> V1 graph -> V1 G1 -> V2 graph -> V2 G1
# Square: repeat the same sequence only after Can G1 is complete.
run_stage can validate
run_stage can s1
run_stage can train-dtheta
run_stage can graph V1
run_stage can g1 V1
run_stage can graph V2
run_stage can g1 V2
```

Repeat the command sequence for `TASK=square` after Can G1. The graph stage
holds out 10% of better demos (seed 0); G1 uses only training-demo switch
sources. V1 trains the robot-window QRL+IQE dθ model for 20k updates and
reports held-out F3. V2 uses physical feature rates from the pre-movement
transitions. Both variants write D1, G0 and variant targets, and G1 results.
If neither variant passes both G1 conditions (median episode Spearman at most
−0.8 and pre-movement positive ΔC fraction at most 25%), skip QC training for
that task.

## QC training, only for tasks passing G1

Use the selected variant's target and gamma from its `d1.json`. Run QC TD then
QC graph serially for each passing task. Use the same seed-0 actor settings as
the v2.0 robomimic run: 300k offline steps, evaluation every 25k for 50
episodes, batch 256, best-of-32, action chunking enabled, alpha 100, sparse
false, and `eval_bc_also=true`. Graph mode uses the selected target NPZ and its
dataset ID, graph hash, discounted unit, and gamma from target metadata. Apply
the same per-process memory wrapper above to each QC run.
