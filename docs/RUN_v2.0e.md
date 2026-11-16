# v2.0e robomimic MH run commands

Run from `/home/url/graphcritic`. Preserve all v2.0d outputs. Start only when
root, QC, FQL, and DQC worktrees are clean. Before every process, record
`free -g`, derive `MemoryMax=min(40% × MemAvailable, 12 GiB)`, and run in a
separate `systemd-run --user --scope` with the one-second RSS watchdog and
`/usr/bin/time -v`. Keep one process active and set
`XLA_PYTHON_CLIENT_PREALLOCATE=false`.

For each task (`TASK=can`, then `TASK=square`), run direct HDF5 inspection,
reset/no-action probe, then S1 as separate processes:

```bash
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
TASK=can
V=$ROOT/outputs/robomimic/${TASK}_mh/v20e
mkdir -p "$V/logs"
free -g | tee "$V/logs/free_before_contract.txt"
CAP_BYTES=$("$PY" experiments/v20_memory.py --record "$V/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP_BYTES}B" \
  /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
  "$PY" experiments/v19_run_with_watch.py --stage "v20e-${TASK}-contract" \
  --memory-cap-bytes "$CAP_BYTES" --abort-json "$V/logs/memory_abort_contract.json" -- \
  "$PY" experiments/v20e_diagnostics.py contract --task "$TASK" \
  --memory-cap-bytes "$CAP_BYTES" --abort-json "$V/logs/memory_abort_contract_inner.json" \
  > "$V/logs/contract.time.log" 2>&1
```

Replace `contract` in the command, stage label, abort path, and log name with
`reset` and then `s1` for the next two processes. The reset probe tests 50
reset seeds and ten zero-action steps per seed. S1 computes the last early
teleport transition, sets `s0=j*+3`, and excludes earlier frames only from
movement/source/V2-rate diagnostics. If any S1 gate fails, stop that task
before graph construction; preserve its data transitions and own-demo costs.

The requested sequential order is Can S1 then Can S2–S3 if gated through,
followed by Square S1 then Square S2–S3 if Can completes its stages. Graph and
G1 commands use one process per variant and are documented in the v2.0d
runbook; adapt their output root to `v20e` and use the v2.0e valid-start
diagnostics. Only tasks passing G1 may reach S4 training.
