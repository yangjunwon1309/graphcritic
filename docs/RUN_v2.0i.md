# v2.0i data and failure analysis

This is an evaluation and demonstration-analysis workflow only. It does not
train or modify a graph or checkpoint. It reads the corrected v2.0f object
world-pose slices, the v2.0g Square checkpoints, and v2.0f Can checkpoints.
Every evaluation process writes each episode's rollout NPZ before starting
the next episode.

## Stage order

Run from `/home/url/graphcritic`, serially:

1. D-a--D-d Square, then Can.
2. D-e Square graph checkpoint 250k at N=1 and N=32, then Square TD 250k at N=32.
3. C Square TD checkpoints 200k, 250k, 300k, each with min(Q heads) at N=4 and N=32.
4. Reclassify the already-recorded D-e rollout episodes using the same phase
   detector as D-a; this reads the NPZ archives and does not rerun policies.

Before every process, verify all four worktrees are clean. Recalculate
`MemoryMax=min(40% × MemAvailable, 12 GiB)` immediately before launch. Run one
process in its own user systemd scope, with the recursive one-second RSS
watcher, `/usr/bin/time -v`, and XLA preallocation disabled.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
cd "$ROOT"

run_stage() {
  local name="$1" output_dir="$2"; shift 2
  mkdir -p "$output_dir/logs"
  test -z "$(git -C "$ROOT" status --porcelain)"
  test -z "$(git -C "$ROOT/third_party/qc" status --porcelain)"
  test -z "$(git -C "$ROOT/third_party/fql" status --porcelain)"
  test -z "$(git -C "$ROOT/third_party/dqc" status --porcelain)"
  free -g | tee "$output_dir/logs/free_before_${name}.txt"
  local CAP
  CAP=$("$PY" experiments/v20_memory.py --record "$output_dir/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${CAP}B" \
    /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
      XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
      V20I_MEMORY_CAP_BYTES="$CAP" \
      V20I_ABORT_JSON="$output_dir/logs/memory_abort_${name}.json" \
      "$PY" experiments/v19_run_with_watch.py \
        --stage "v20i-${name}" --memory-cap-bytes "$CAP" \
        --abort-json "$output_dir/logs/memory_abort_${name}.json" -- \
        "$PY" "$@" > "$output_dir/logs/${name}.time.log" 2>&1
}

run_data() {
  local task="$1"
  local OUT="$ROOT/outputs/robomimic/${task}_mh/v20i"
  run_stage "data_${task}" "$OUT" experiments/v20i_data_analysis.py \
    --task "$task"
}

run_data square
run_data can

SQ=/home/url/graphcritic/outputs/robomimic/square_mh/v20i
run_eval() {
  local method="$1" step="$2" ns="$3" record="$4" aggregation="$5"
  local name="${method}_${aggregation}_step_${step}"
  local args=(experiments/v20i_rollout_eval.py --task square --method "$method" \
    --step "$step" --ns $ns --aggregation "$aggregation" --episodes 50 \
    --output "$SQ/eval/${name}.json")
  if [[ "$record" == yes ]]; then args+=(--record-rollouts); fi
  run_stage "$name" "$SQ" "${args[@]}"
}

run_eval graph 250000 "1 32" yes checkpoint
run_eval td 250000 "32" yes checkpoint
run_eval td 200000 "4 32" no min
run_eval td 250000 "4 32" no min
run_eval td 300000 "4 32" no min
run_stage "reclassify_rollouts" "$SQ" experiments/v20i_reclassify_rollouts.py
```

The closed-gripper threshold is `q0-q1 <= 0.06`. Across the HDF5 demos,
open plateaus are near 0.08 while object-held minima have p50 0.049 (Can) and
0.030–0.049 (Square), so 0.06 separates the observed open and held ranges.
Lift additionally requires a 1 cm rise from rest. This threshold is used for
phase boundaries, regrasp, slip, and D-e failure labels.

`data_analysis.json` contains D-a--D-d summaries and per-demonstration event
counts. D-e rollout NPZ files are written below
`outputs/robomimic/square_mh/v20i/rollouts/`. Each archive has per-step
observations/actions and per-decision chosen chunks, candidate scores, and raw
critic-head values. The matching JSON records episode success and phase
boundaries. TD min-aggregation outputs are stored separately from the
v2.0h mean-aggregation and graph results.
