# v2.0d robomimic MH run commands

Run from `/home/url/graphcritic`. Each stage is a separate process. Before
each stage, confirm root, QC, FQL, and DQC are clean; record `free -g`; derive
`MemoryMax=min(40% × MemAvailable, 12 GiB)`; and run under the one-second RSS
watcher and `/usr/bin/time -v`. Keep only one process active and set
`XLA_PYTHON_CLIENT_PREALLOCATE=false`.

Example for the direct HDF5 contract inspection (repeat sequentially for
`--task square`):

```bash
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
TASK=can
V=$ROOT/outputs/robomimic/${TASK}_mh/v20d
mkdir -p "$V/logs"
free -g | tee "$V/logs/free_before_contract.txt"
CAP_BYTES=$("$PY" experiments/v20_memory.py --record "$V/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP_BYTES}B" \
  /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" experiments/v19_run_with_watch.py --stage "v20d-${TASK}-contract" \
  --memory-cap-bytes "$CAP_BYTES" --abort-json "$V/logs/memory_abort_contract.json" -- \
  "$PY" experiments/v20d_diagnostics.py contract --task "$TASK" \
  --memory-cap-bytes "$CAP_BYTES" --abort-json "$V/logs/memory_abort_inner.json" \
  2>&1 | tee "$V/logs/contract.time.log"
```

The later S1, V1/V2 graph, D1/G1, and conditional QC commands will be added as
their gates and artifacts are produced. Outputs are isolated under
`outputs/robomimic/{can,square}_mh/v20d/`.

The movement S1 stage uses the same wrapper, with `--stage v20d-${TASK}-s1`
and the child command:

```bash
"$PY" experiments/v20d_diagnostics.py s1 --task "$TASK" \
  --memory-cap-bytes "$CAP_BYTES" --abort-json "$V/logs/memory_abort_s1.json"
```

Movement detection scans every five-transition window beginning at frame 3 or
later. Potential candidates are separately restricted to 5-frame chunk
boundaries whose full trailing window begins at frame 3 or later.
