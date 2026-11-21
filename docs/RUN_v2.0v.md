# v2.0v reproduction

Run one stage at a time. `collect` is gated on a passing `gate.json`.

```bash
experiments/v20v_run_stage.sh gate
experiments/v20v_run_stage.sh collect
experiments/v20v_run_stage.sh analyze
```

The stages use the v2.0p P1/P2 300k checkpoints and the v2.0q R0 rollout
records. Counterfactual outcomes are written one selected state at a time to
`outputs/robomimic/square_mh/v20v/states/`.
