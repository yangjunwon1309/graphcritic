# v2.1b local-rate graph workflow

The subset HDF5 files and G0 selection lists from v2.1 are reused without
rewriting. Run from the repository root after committing the implementation.
Every process checks all four worktrees clean, recalculates its memory cap,
uses a recursive one-second RSS guard, and is wrapped with `/usr/bin/time -v`.

```bash
experiments/v21b_run.sh a0
experiments/v21b_run.sh can-bc
experiments/v21b_run.sh can-gsr
experiments/v21b_run.sh can-graph
experiments/v21b_run.sh square-bc
experiments/v21b_run.sh square-gsr
experiments/v21b_run.sh square-graph
experiments/v21b_run.sh summary
```

`a0` rechecks the v2.1 G0 subset IDs/hash and absorbing-goal G1 arrays, then
builds each local-rate graph, exact pair audit, original-GSR diagnostic,
graph targets, and both weight vectors. Actor stages are blocked unless both
task graph gates pass. The prescribed actor runs are ordered Can BC, Can GSR,
Can graph+AWR (evaluated N=1 and N=32), then the same three Square runs.
Artifacts are stored under `outputs/robomimic/{can,square}_mh/v21b/`.
