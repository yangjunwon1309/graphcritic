# Graph Critic v2.0m runbook

All commands use the bench environment and one process per stage. Recompute
`MemoryMax` immediately before each process; the wrapper samples the process
tree every second and records an abort JSON above 80% of the cap.

```bash
cd /home/url/graphcritic
ROOT=/home/url/graphcritic
PY="$ROOT/.pixi/envs/bench/bin/python"
OUT="$ROOT/outputs/robomimic/square_mh/v20m"
DATA=/home/url/.robomimic/square/mh/low_dim_v15.hdf5
```

## Convert delta actions

This stage restores every saved demonstration state, sends its recorded action
through the robosuite 1.5.1 OSC controller, and stores the resulting goal as
position + row-major rotation-6D + gripper. It writes raw and per-dimension
min/max-normalized float32 arrays to disk.

```bash
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20m-convert-actions --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/abort_convert.json" -- \
  "$PY" "$ROOT/experiments/v20m_convert_actions.py" convert --dataset "$DATA" --output-dir "$OUT/actions"
```

## Replay validation gate

The replay restores each demo's initial state and model, then executes the
absolute actions in the OSC environment configured with
`input_type="absolute"` and `input_ref_frame="world"`. Do not start training
unless success is at least 95% and final object position error p90 is below
0.01 m.

```bash
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20m-absolute-replay --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/abort_replay.json" -- \
  "$PY" "$ROOT/experiments/v20m_convert_actions.py" replay --dataset "$DATA" --actions "$OUT/actions/absolute_actions_raw.npy" --metadata "$OUT/actions/action_metadata.json" --output "$OUT/action_replay_validation.json"
```

If the gate fails, stop. The optional diagnostic replays original delta actions
only for demos that failed absolute replay:

```bash
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20m-delta-diagnostic --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/abort_delta.json" -- \
  "$PY" "$ROOT/experiments/v20m_convert_actions.py" delta-failure-check --dataset "$DATA" --selection-json "$OUT/action_replay_validation.json" --output "$OUT/delta_failure_diagnostic.json"
```

The replay gate failed in this run, so R1/R2 training and nested evaluation
were not run. If a future conversion passes the gate, QC accepts
`--robomimic_absolute_actions`, `--robomimic_action_metadata`, and
`--robomimic_two_frame_history=True`. The v2.0h nested evaluator reads the
same flags and supports the configured proposal pool size.
