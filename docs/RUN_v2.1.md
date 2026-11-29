# v2.1 GSR composition workflow

Run from the repository root after committing the workflow implementation and
confirming that root, QC, FQL, and DQC worktrees are clean. The stage runner
checks this before every process, recalculates the memory cap, creates a
separate systemd scope, and records the process-tree RSS watcher and
`/usr/bin/time -v` output.

```bash
# A0: subset generation, Can and Square d_theta training, graph construction,
# and all A0 gates. Any failed gate stops before the six DQC actor runs.
experiments/v21_run.sh a0

# Main runs, in the requested order. Each invocation trains one model only.
experiments/v21_run.sh can-bc
experiments/v21_run.sh can-gsr
experiments/v21_run.sh can-graph
experiments/v21_run.sh square-bc
experiments/v21_run.sh square-gsr
experiments/v21_run.sh square-graph
experiments/v21_run.sh summary

# The full ordered workflow can also be launched as one shell driver; it still
# starts every stage as its own capped process and checks clean worktrees.
experiments/v21_run.sh all
```

Can WO20 means all worse demonstrations plus a random 20% of okay demos;
Square WO50 means all worse plus a random 50% of okay demos. These are the
paper's Worse-Okay20 and Nut Assembly Worse-Okay50 compositions
([GSR paper, Section IV](https://arxiv.org/html/2407.15403)). The selected demo
IDs and subset hashes are saved under each task's `v21` output directory.

The GSR reweighting uses the paper's task-specific `beta1` and `beta2` from
Table IV. The table's `alpha` is also recorded, but is not applied because it
sets the threshold for GSR's augmented similarity edges, which this workflow
does not add. Table IV does not specify neighborhood counts M and K; this
workflow records and uses M=K=16. GSR retrieval weighting is applied to the
v2.0g V1 graph without adding GSR similarity edges.

```text
outputs/robomimic/{can,square}_mh/v21/
```
