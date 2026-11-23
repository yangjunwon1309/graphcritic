# v2.0w Can MG reproduction

The workflow requires the canonical robomimic Can MG low-dimensional HDF5 at
`~/.robomimic/can/mg/low_dim_sparse_v15.hdf5`. To override that path, set
`ROBOMIMIC_CAN_MG_PATH` before invoking the stage runner. Each invocation
checks that the root, QC, FQL, and DQC worktrees are clean, recalculates the
systemd memory cap, and runs one watched process.

Run stages sequentially. The script enforces the A0 and graph gates before
starting dθ or DQC training:

```bash
experiments/v20w_run.sh a0
experiments/v20w_run.sh dtheta
experiments/v20w_run.sh graph
experiments/v20w_run.sh m1
experiments/v20w_run.sh m2
experiments/v20w_run.sh m3
experiments/v20w_run.sh b
```

Artifacts are written beneath `outputs/robomimic/can_mg/v20w/`. The dθ
checkpoint is trained for 20k updates; DQC runs use seed 0 and 300k updates.
