# v2.1c reproduction commands

Run the hard gates first. Training commands refuse to proceed unless every
G0, A1–A6, and B1 gate passed.

```bash
cd /home/url/graphcritic
experiments/v21c_run.sh gate
experiments/v21c_run.sh can-bc
experiments/v21c_run.sh square-bc
experiments/v21c_run.sh summary
```

Each stage checks all four worktrees are clean, recomputes its user-scope
`MemoryMax`, runs with the one-second RSS watcher and `/usr/bin/time -v`, and
uses `.pixi/envs/bench/bin/python` with
`XLA_PYTHON_CLIENT_PREALLOCATE=false`.
