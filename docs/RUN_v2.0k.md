# v2.0k Square neighbor-action contrast runbook

All v2.0k output is under `outputs/robomimic/square_mh/v20k/`. Existing
v2.0g, v2.0h, v2.0i, and v2.0j artifacts are read-only inputs. The pair
arrays contain only `int32 x_row`, `int32 y_row`, and `float32 target` in
separate `.npy` files; QC memory-maps them and gathers only the current
minibatch observations and actions.

Run from `/home/url/graphcritic` with the bench interpreter. Before each stage,
check that root, QC, FQL, and DQC are clean; capture `free -g`; and recompute
`MemoryMax=min(40% × MemAvailable, 12 GiB)`. Each stage runs in its own
`systemd-run --user --scope`, under `/usr/bin/time -v` and the one-second
process-tree RSS watcher that aborts above 80% of the cap and writes JSON.
Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`; run one stage at a time.

## C0 pair audit and artifact creation

Run after the implementation commits. C0 reads Square V1 `cost_steps`, the
v2.0g target validity/loss mask, and v2.0i phase boundaries. It evaluates
`epsilon_p={0.005,0.010,0.020}` m, selects the smallest value with at least
30% matched source nodes, and falls back to 0.020 m if none reaches 30%.
Only train-split pairs are written for P1.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/square_mh/v20k
cd "$ROOT"
git -C "$ROOT" status -sb
git -C "$ROOT/third_party/qc" status -sb
git -C "$ROOT/third_party/fql" status -sb
git -C "$ROOT/third_party/dqc" status -sb
test -z "$(git -C "$ROOT" status --porcelain)"
test -z "$(git -C "$ROOT/third_party/qc" status --porcelain)"
test -z "$(git -C "$ROOT/third_party/fql" status --porcelain)"
test -z "$(git -C "$ROOT/third_party/dqc" status --porcelain)"
free -g | tee "$OUT/logs/free_before_c0.txt"
CAP=$("$PY" experiments/v20_memory.py --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
  "$PY" experiments/v19_run_with_watch.py --stage v20k-c0 \
    --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/memory_abort_c0_wrapper.json" -- \
    "$PY" experiments/v20k_contrast_pairs.py --memory-cap-bytes "$CAP" \
      --abort-json "$OUT/logs/memory_abort_c0.json" \
  > "$OUT/logs/c0.time.log" 2>&1
```

The selected pair manifest is
`outputs/robomimic/square_mh/v20k/pairs/eps_0.020/contrast_pairs.json`.
The completed C0 audit selected `epsilon_p=0.020` m: no tested radius reached
30% matched source nodes. The selected artifact has pair content SHA256
`4093c62a462f38a20295cb88b0a656c42ede3cd3213ea5ca072c93c0c74217aa`. The
manifest records the
dataset ID, graph hash, QC observation-order hash, and hashes of all three
arrays.

## P1 graph critic training

Use the selected pair manifest and exact values from its metadata. The existing
Square V1 target is used with `gamma=0.995`; the actor receives only the
standard dataset BC loss. The contrast critic term is enabled by
`--contrast_pairs` and is the same-size minibatch mean added to the standard
data regression loss.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
QC=$ROOT/third_party/qc
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/square_mh/v20k
PAIR=$OUT/pairs/eps_0.020/contrast_pairs.json
PAIR_HASH=4093c62a462f38a20295cb88b0a656c42ede3cd3213ea5ca072c93c0c74217aa
DATASET_ID=robomimic:square-mh-low_dim:da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d
GRAPH_HASH=a79eae6ef2e67c3ef72ec7138774386034e05f375e8e9882d0c9f82fef2eccd9
TARGET=$ROOT/outputs/robomimic/square_mh/v20g/graphs/v1/targets.npz
TARGET_VALUES=$ROOT/outputs/robomimic/square_mh/v20g/graphs/v1/target_values.npy
cd "$ROOT"
git -C "$ROOT" status -sb
git -C "$QC" status -sb
git -C "$ROOT/third_party/fql" status -sb
git -C "$ROOT/third_party/dqc" status -sb
test -z "$(git -C "$ROOT" status --porcelain)"
test -z "$(git -C "$QC" status --porcelain)"
test -z "$(git -C "$ROOT/third_party/fql" status --porcelain)"
test -z "$(git -C "$ROOT/third_party/dqc" status --porcelain)"
free -g | tee "$OUT/logs/free_before_p1.txt"
CAP=$("$PY" experiments/v20_memory.py --record "$OUT/logs/memory_caps.jsonl" --print-cap)
cd "$QC"
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$QC" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20k-square-p1 \
    --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/memory_abort_p1_wrapper.json" -- \
    "$PY" main.py --run_group=v20k-square-qc-contrast-s0 --seed=0 \
      --env_name=square-mh-low_dim --save_dir="$OUT/runs/P1/seed0" \
      --graph_targets="$TARGET" --graph_target_values="$TARGET_VALUES" \
      --graph_dataset_id="$DATASET_ID" --graph_expected_hash="$GRAPH_HASH" \
      --contrast_pairs="$PAIR" --contrast_pair_expected_hash="$PAIR_HASH" \
      --contrast_pair_dataset_id="$DATASET_ID" --contrast_pair_graph_hash="$GRAPH_HASH" \
      --eval_bc_also=true --offline_steps=300000 --online_steps=0 \
      --eval_interval=25000 --save_interval=25000 --eval_episodes=50 \
      --discount=0.995 --horizon_length=5 --sparse=false \
      --agent=agents/acfql.py --agent.action_chunking=true \
      --agent.actor_type=best-of-n --agent.actor_num_samples=32 \
      --agent.batch_size=256 --agent.lr=0.0003 --agent.layer_norm=true \
      --agent.alpha=100 --agent.num_qs=2 --agent.q_agg=mean \
      --agent.critic_mode=graph --agent.graph_target_unit=steps \
      --agent.graph_target_kind=discounted --agent.graph_target_gamma=0.995 \
      --agent.bc_weight_mode=none \
  > "$OUT/logs/p1.time.log" 2>&1
```

## P1 nested N evaluation

Find the checkpoint run directory by locating the newly generated `flags.json`
under `runs/P1/seed0`. Run one checkpoint per process, in checkpoint order
200k, 250k, 300k. Each process evaluates reset seeds 0–49 and nested proposal
prefixes N=1,4,32 using the v2.0h evaluator.

```bash
RUN_DIR=$OUT/runs/P1/seed0/qc/v20k-square-qc-contrast-s0/square-mh-low_dim/sd00020261117_232354
for STEP in 200000 250000 300000; do
  # For each STEP: verify all four worktrees are clean, recalculate CAP, then:
  systemd-run --user --scope -p "MemoryMax=${CAP}B" \
    /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
    "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
      --stage "v20k-square-p1-nsweep-${STEP}" --memory-cap-bytes "$CAP" \
      --abort-json "$OUT/logs/memory_abort_nsweep_${STEP}_wrapper.json" -- \
      "$PY" "$ROOT/experiments/v20h_nsweep_eval.py" \
        --run-dir "$RUN_DIR" --checkpoint "$RUN_DIR/params_${STEP}.pkl" \
        --checkpoint-step "$STEP" --run-label graph --seed 0 --episodes 50 \
        --candidate-counts 1 4 32 --output "$OUT/eval/p1_step_${STEP}.json" \
    > "$OUT/logs/nsweep_${STEP}.time.log" 2>&1
done
```

## A3 early-close recheck

The v2.0j A3 stage accepts an alternate run directory, checkpoint, and output
path. Run this once at P1 checkpoint 250k, after the three N-sweep stages.
It uses a separate monitored process and does not write to v2.0j outputs.

```bash
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20k-square-p1-a3 \
    --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/memory_abort_a3_wrapper.json" -- \
    "$PY" "$ROOT/experiments/v20j_grasp_analysis.py" a3 --method graph \
      --run-dir "$RUN_DIR" --checkpoint "$RUN_DIR/params_250000.pkl" \
      --checkpoint-step 250000 --output "$OUT/a3_p1.json" \
      --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/memory_abort_a3.json" \
  > "$OUT/logs/a3.time.log" 2>&1
```
