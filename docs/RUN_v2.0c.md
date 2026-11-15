# Graph Critic v2.0c — robomimic MH event correction

This continuation writes to `outputs/robomimic/{can,square}_mh/v20c/` and
preserves v2.0/v2.0b artifacts. Run each stage in its own process, one at a
time. The wrapper records `MemTotal` and `MemAvailable`, applies
`MemoryMax=min(40% × MemAvailable, 12 GiB)`, watches recursive RSS every
second, and records peak RSS with `/usr/bin/time -v`. XLA preallocation is
disabled.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
cd "$ROOT"

run_stage() {
  local task="$1" stage="$2"
  local V="$ROOT/outputs/robomimic/${task}_mh/v20c"
  mkdir -p "$V/logs"
  free -g | tee "$V/logs/free_before_${stage}.txt"
  local CAP_BYTES
  CAP_BYTES=$("$PY" experiments/v20_memory.py --record "$V/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${CAP_BYTES}B" \
    /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
      XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
      "$PY" experiments/v19_run_with_watch.py \
        --stage "v20c-${task}-${stage}" --memory-cap-bytes "$CAP_BYTES" \
        --abort-json "$V/memory_abort_${stage}.json" -- \
        "$PY" experiments/v20c_diagnostics.py \
          --stage "$stage" --task "$task" --memory-cap-bytes "$CAP_BYTES" \
      2>&1 | tee "$V/logs/${stage}.time.log"
}

run_stage can s1
# Proceed to Can S2/S3 only when can_mh/v20c/s1.json reports gate_passed=true.
# Then run Square S1 followed by its S2/S3 only when Square S1 passes.
```

## S1 event definitions

The settling point is the end of the first run of ten consecutive per-frame
object displacements below 1 mm. Five-frame object motion above 5 mm is
searched only in windows entirely after settling. Definition A requires a
closing onset before that movement. Definition B requires opening at or below
the demonstration's 20th percentile, five-frame object movement, and less
than 1 cm change in world EEF-object distance. Select A if its event-predicate
rate is at least 80%; otherwise select B. Stop if QC row alignment fails or
the selected definition is below 80%. A detected event without a usable five-frame pre-grasp window
is excluded from primitive extraction, while all aligned transition rows
remain in the data graph and target inputs.

The 14D object block is pose `[0:7]`, relative translation `[7:10]`, and
relative quaternion `[10:14]`. The coordinate audit compares world-frame and
EEF-frame hypotheses, both translation signs, both rotation directions, and
xyzw/wxyz EEF quaternion order against `object_position - eef_position`.
World EEF-object distances use the direct world positions. Twelve per-frame
CSV samples (four per worker skill, RNG seed 0) include settling, first
movement, closing onset, and selected grasp frame columns.
