# v2.0t reproduction commands

Run each rollout as a separate process, in order. The stage wrapper verifies
that the root, QC, FQL, and DQC worktrees are clean and recalculates the memory
cap immediately before launch.

```bash
cd /home/url/graphcritic
experiments/v20t_run_stage.sh o1
experiments/v20t_run_stage.sh o2
```

O1 reads the v2.0p P1 300k actor and P2 300k graph critic. O2 reads the same
P1 actor and its P1 G0 critic. Episode recordings are written one episode at a
time under `outputs/robomimic/square_mh/v20t/rollouts/`; stage timing and memory
records are written under `outputs/robomimic/square_mh/v20t/logs/`.
