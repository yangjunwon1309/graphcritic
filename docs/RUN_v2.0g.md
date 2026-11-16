# v2.0g robomimic MH runbook

Run from `/home/url/graphcritic`. All v2.0g files go under
`outputs/robomimic/{can,square}_mh/v20g/`; v2.0f artifacts are inputs only.
The Can advantage weights are built from the complete v2.0f V1 graph C, while
the Can V1 policy target remains the v2.0f V1 target. G0 is rebuilt with the
V1 valid/loss mask and fixed `gamma=0.995`.

Before each process, record `free -g`, verify root/QC/FQL/DQC worktrees are
clean, and recompute `MemoryMax=min(40% × MemAvailable, 12 GiB)`. Run one
process at a time in a new systemd user scope with `/usr/bin/time -v`, the
one-second process-tree RSS watcher (terminate and write JSON above 80% of the
cap), and `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Set the CUDA and MuJoCo
environment shown below. The root diagnostics also run their own one-second
watcher. Weight arrays are row-aligned float32; QC loads them with `mmap_mode="r"`
and checks the dataset ID, row count, observation-order hash, and content hash.

## Root stage wrapper

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
cd "$ROOT"

run_root() {
  local task="$1" stage="$2" variant="${3:-}"
  local OUT="$ROOT/outputs/robomimic/${task}_mh/v20g"
  mkdir -p "$OUT/logs"
  git -C "$ROOT" status -sb
  git -C "$ROOT/third_party/qc" status -sb
  git -C "$ROOT/third_party/fql" status -sb
  git -C "$ROOT/third_party/dqc" status -sb
  free -g | tee -a "$OUT/logs/free_before_${stage}${variant:+_${variant}}.txt"
  local CAP
  CAP=$("$PY" experiments/v20_memory.py --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  local ARGS=("$stage" --task "$task" --memory-cap-bytes "$CAP"
    --abort-json "$OUT/logs/memory_abort_${stage}${variant:+_${variant}}.json")
  if [[ -n "$variant" ]]; then ARGS+=(--variant "$variant"); fi
  systemd-run --user --scope -p "MemoryMax=${CAP}B" \
    /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
    "$PY" experiments/v19_run_with_watch.py \
      --stage "v20g-${task}-${stage}${variant:+-${variant}}" \
      --memory-cap-bytes "$CAP" \
      --abort-json "$OUT/logs/memory_abort_${stage}${variant:+_${variant}}_wrapper.json" -- \
      "$PY" experiments/v20g_diagnostics.py "${ARGS[@]}" \
    > "$OUT/logs/${stage}${variant:+_${variant}}.time.log" 2>&1
}

run_p0() {
  local OUT="$ROOT/outputs/robomimic/can_mh/v20g"
  mkdir -p "$OUT/logs"
  free -g | tee "$OUT/logs/free_before_p0.txt"
  local CAP
  CAP=$("$PY" experiments/v20_memory.py --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${CAP}B" \
    /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
    "$PY" experiments/v19_run_with_watch.py --stage v20g-p0 \
      --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/memory_abort_p0_wrapper.json" -- \
      "$PY" experiments/v20g_adv_weights.py --task can --memory-cap-bytes "$CAP" \
      --abort-json "$OUT/logs/memory_abort_p0.json" \
    > "$OUT/logs/p0.time.log" 2>&1
}
```

## P0–P3 order

Run the root tests and QC tests first, commit the root and QC changes, and
confirm all four repositories are clean. Then run P0. Stop if P0 tests or
artifact validation fail.

```bash
run_p0
run_root can s1
```

Can reuses its v2.0f Can V1 data graph, target, and dθ model. P1 then trains
QC graph with graph-advantage BC weights; P2 trains QC graph with G0. Each QC
command runs in its own scope and should use the same cap/watcher pattern as
`run_root`, but with cwd `/home/url/graphcritic/third_party/qc` and
`PYTHONPATH="$ROOT/third_party/qc"`.

| Setting | Value |
|---|---|
| Can V1 graph target | `outputs/robomimic/can_mh/v20f/graphs/v1/targets.npz` |
| Can V1 target memmap | `outputs/robomimic/can_mh/v20g/targets/can_v1_values.npy` |
| Can V1 graph hash | `4328398fb3bd2e592d46a1dbc9ea8eda373b9c774c074cb517947cd30b520222` |
| Can G0 target | `outputs/robomimic/can_mh/v20g/graphs/g0/targets.npz` |
| Can G0 target memmap | `outputs/robomimic/can_mh/v20g/graphs/g0/target_values.npy` |
| Can G0 graph hash | `d9a6b16532d930debe96410077df611141d6f0f145c5b9393e544294cec23d34` |
| Dataset ID | `robomimic:can-mh-low_dim:c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7` |
| Common training | seed 0, 300k offline, 25k evaluation, 50 episodes, batch 256, best-of-32, chunk 5, lr 3e-4, alpha 100, two Qs, layer norm, mean Q aggregation, sparse false |

P3 runs for Square after Can P1 and P2 complete. Run `run_root square s1`,
then `run_root square graph V1`, `run_root square g1 V1`, and the same for V2.
The v2.0f Square dθ checkpoint is reused. If neither G1 passes, skip Square
P4. If both pass, select V1; otherwise select the only passing variant.

## P1/P2/P4 QC command template

The shared command template below shows all training fields that must remain
fixed; invoke it once per requested run, in a separate memory-capped scope.
`WEIGHT_ARGS` is empty for G0 and non-weighted runs. For P1 it contains the
three flags shown in the comment and `--agent.bc_weight_mode=graph_adv`.

```bash
python main.py \
  --run_group="$GROUP" --seed=0 --env_name="$ENV" --save_dir="$RUNS" \
  --graph_targets="$TARGET" --graph_target_values="$TARGET_VALUES" \
  --graph_dataset_id="$DATASET_ID" \
  --graph_expected_hash="$GRAPH_HASH" --eval_bc_also=true \
  --offline_steps=300000 --online_steps=0 --eval_interval=25000 \
  --save_interval=25000 --eval_episodes=50 --discount="$GAMMA" \
  --horizon_length=5 --sparse=false \
  --agent=agents/acfql.py --agent.action_chunking=true \
  --agent.actor_type=best-of-n --agent.actor_num_samples=32 \
  --agent.batch_size=256 --agent.lr=0.0003 --agent.layer_norm=true \
  --agent.alpha=100 --agent.num_qs=2 --agent.q_agg=mean \
  --agent.critic_mode=graph --agent.graph_target_unit=steps \
  --agent.graph_target_kind=discounted --agent.graph_target_gamma="$GAMMA" \
  --agent.bc_weight_mode="$WEIGHT_MODE" ${WEIGHT_ARGS[@]}

# P1 only:
# --bc_weights=.../weights/graph_adv.npy
# --bc_weight_expected_hash=<weights_content_sha256 from graph_adv.json>
# --bc_weight_dataset_id=<Can dataset ID>
```

P2 uses `WEIGHT_MODE=none`; P1 uses `WEIGHT_MODE=graph_adv`. For Square P4,
use the `target_values.npy` emitted next to the selected variant's `targets.npz`.
P4 first runs
Square QC TD using `--agent.critic_mode=td`, `--agent.bc_weight_mode=none`,
and no graph-target flags; then run QC graph with the selected V1/V2 target and
that target's gamma and graph hash. Evaluate the same actor's unscored BC
candidate using `--eval_bc_also=true` in every run.
