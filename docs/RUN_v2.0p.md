# v2.0p Square DQC source ablation runbook

All new artifacts are under `outputs/robomimic/square_mh/v20p/`. The source
checkpoints and v2.0o target/weight artifacts are read-only. Each stage checks
all four worktrees clean, recalculates
`MemoryMax=min(40% × MemAvailable, 12 GiB)`, runs in a separate user systemd
scope with `/usr/bin/time -v`, and uses a one-second recursive psutil watcher
that records and aborts above 80% of the cap. Python is
`.pixi/envs/bench/bin/python`; XLA preallocation is disabled. Run stages
sequentially.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
DQC=$ROOT/third_party/dqc
PY=$ROOT/.pixi/envs/bench/bin/python
STAGE=$ROOT/experiments/v20p_run_stage.sh
OUT=$ROOT/outputs/robomimic/square_mh/v20p
V20O=$ROOT/outputs/robomimic/square_mh/v20o
```

## P0 — generate G0 targets and check the gate

```bash
cd "$ROOT"
"$STAGE" p0-g0 "$OUT" -- "$PY" "$ROOT/experiments/v20p_g0_prepare.py" --output "$OUT"
```

Do not train unless `p0.json` reports `status: pass`. It contains the target,
row, loss-mask, advantage, graph-vs-G0 checks, and the v2.0o configuration
snapshot with the proposed P1/P2 differences.

## P1 — G0 critic + unweighted BC

```bash
cd "$DQC"
"$STAGE" p1-g0-bc-train "$OUT" -- "$PY" main.py \
  --run_group=v20p-square-p1-g0-bc-s0 --seed=0 --env_name=square-mh-low_dim \
  --task_mode=robomimic --save_dir="$OUT/runs/P1" \
  --offline_steps=300000 --log_interval=5000 --eval_interval=50000 \
  --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
  --best_of_n_eval_values=1,4 --critic_mode=graph --agent=agents/dqc.py \
  --graph_targets="$OUT/g0/graph_targets.npz" \
  --graph_dataset_id=robomimic:square-mh-low_dim:da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d \
  --agent.batch_size=256 --agent.lr=0.0003 --agent.discount=0.995 \
  --agent.policy_chunk_size=5 --agent.backup_horizon=5 \
  --agent.use_chunk_critic=False --agent.graph_target_level=action \
  --agent.num_qs=2 --agent.q_agg=mean --agent.best_of_n=4 \
  --agent.bc_weight_mode=none
```

N=1 is a single actor proposal; with one candidate, critic ranking cannot change
the action. N=4 uses critic selection.

## P2 — graph critic without AWR

```bash
cd "$DQC"
"$STAGE" p2-graph-no-awr-train "$OUT" -- "$PY" main.py \
  --run_group=v20p-square-p2-graph-no-awr-s0 --seed=0 --env_name=square-mh-low_dim \
  --task_mode=robomimic --save_dir="$OUT/runs/P2" \
  --offline_steps=300000 --log_interval=5000 --eval_interval=50000 \
  --save_interval=50000 --eval_episodes=50 --video_episodes=0 \
  --best_of_n_eval_values=4 --critic_mode=graph --agent=agents/dqc.py \
  --graph_targets="$V20O/dqc/graph_targets.npz" \
  --graph_dataset_id=robomimic:square-mh-low_dim:da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d \
  --agent.batch_size=256 --agent.lr=0.0003 --agent.discount=0.995 \
  --agent.policy_chunk_size=5 --agent.backup_horizon=5 \
  --agent.use_chunk_critic=False --agent.graph_target_level=action \
  --agent.num_qs=2 --agent.q_agg=mean --agent.best_of_n=4 \
  --agent.bc_weight_mode=none
```

## P3 — existing graph+AWR checkpoints, actor-only N=1

The six v2.0o checkpoints are required. This stage does not train or call the
critic for action selection.

```bash
RUN=$V20O/runs/DQC_graph/seed0/dqc/v20o-square-dqc-graph-s0/sd00020261119_225935
for STEP in 50000 100000 150000 200000 250000 300000; do
  "$STAGE" "p3-graph-awr-n1-${STEP}" "$OUT" -- "$PY" "$ROOT/experiments/v20p_eval_n1.py" \
    --run-dir "$RUN" --checkpoint-step "$STEP" --task square \
    --output "$OUT/p3/graph_awr_n1_step_${STEP}.json" --episodes 50
done
```

Reset seeds are 0–49 for each training checkpoint and P3 evaluation. No other
tasks, seeds, candidate counts, or videos are run.
