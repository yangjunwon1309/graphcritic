# v2.1e checkpoint protocol

Run each command to completion before starting the next. Every stage checks
that the root, QC, FQL, and DQC worktrees are clean, recomputes its memory cap,
and launches one guarded process with the bench Python environment.

```bash
experiments/v21e_run.sh gate
experiments/v21e_run.sh can-bc
experiments/v21e_run.sh can-graph
experiments/v21e_run.sh square-bc
experiments/v21e_run.sh square-graph
experiments/v21e_run.sh final-can
experiments/v21e_run.sh final-square
experiments/v21e_run.sh summary
```

The training runs evaluate only at N=1 with reset seeds 0–49. Final evaluation
selects each run's top three screening checkpoints and uses reset seeds
1000–1049. The GRAPH run is evaluated at N=1 and N=32; N=32 uses the 300k
action critic.
