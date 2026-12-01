# v2.1t-gc Transport WO reproduction

Run from `/home/url/graphcritic` on `quasi_develop`. The workflow writes only
to `outputs/robomimic/transport_mh/v21t_gc/`; every command runs as one guarded
stage with a fresh memory cap, `/usr/bin/time -v`, and the recursive RSS
watcher.

```bash
experiments/v21t_gc_run.sh data
experiments/v21t_gc_run.sh audit
experiments/v21t_gc_run.sh graph
experiments/v21t_gc_run.sh g2
experiments/v21t_gc_run.sh targets
experiments/v21t_gc_run.sh g3
experiments/v21t_gc_run.sh b0
experiments/v21t_gc_run.sh train-bc
experiments/v21t_gc_run.sh train-graph
experiments/v21t_gc_run.sh summary
```

Training exits unless G0/G1, G2, G3, and B0 records pass. Both training
stages set `eval_interval=0`, `eval_episodes=0`, and `video_episodes=0`; the
runner verifies that no evaluation rows were written. The BC stage precedes
GRAPH. Evaluation is reserved for the notebook workflow in the task spec.
