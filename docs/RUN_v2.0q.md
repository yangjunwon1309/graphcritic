# v2.0q reproduction commands

Run from `/home/url/graphcritic` with the bench environment installed. The
stage wrapper verifies that root, QC, FQL, and DQC worktrees are clean before
each process, recalculates `MemoryMax=min(40% × MemAvailable, 12 GiB)`, starts a
one-second process-tree RSS watcher, and wraps each process with
`/usr/bin/time -v`.

Stages are intentionally sequential:

```bash
experiments/v20q_run_stage.sh r0
experiments/v20q_run_stage.sh d1
experiments/v20q_run_stage.sh d2
experiments/v20q_run_stage.sh d3
```

R0 writes one compressed NPZ per episode under
`outputs/robomimic/square_mh/v20q/r0/`. D1, D2, and D3 write their summaries
to `d1.json`, `d2.json`, and `d3.json`; D1 also writes the horizon-calibration
plot. Checkpoint files are opened read-only.
