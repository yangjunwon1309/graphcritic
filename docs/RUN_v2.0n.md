# v2.0n Square BC action/history ablation

This run compares four flow-BC policies: delta/one-frame, delta/two-frame,
absolute/one-frame, and absolute/two-frame. Each uses seed 0, 100k updates,
batch 256, five-action chunks, one unscored proposal, and 50 reset seeds at
50k and 100k. Ten better demonstrations selected with NumPy seed 0 are
excluded from sequence starts. The actor and critic network definitions keep
the QC defaults; `bc_only=true` leaves critic parameters inert and selects no
critic scores.

All data-dependent observations are the v2.0m reconstructed relative-pose
memmaps. Absolute actions use the saved v2.0m normalized action memmap. The
two-frame history is built by row indices when QC forms a batch; no stacked
observation copy is written. Delta actions use the original seven-dimensional
robomimic actions. All evaluation uses `reset_seed_start=0`.

## Runner

Run each command below sequentially. It checks all four repositories clean,
records the memory sample and cap, then starts one process in its own user
systemd scope. The RSS watcher samples every second and aborts above 80% of the
cap; `/usr/bin/time -v` records each stage. The cap helper recomputes
`min(40% × MemAvailable, 12 GiB)` immediately before the stage.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
QC="$ROOT/third_party/qc"
PY="$ROOT/.pixi/envs/bench/bin/python"
OUT="$ROOT/outputs/robomimic/square_mh/v20n"
ACTIONS="$ROOT/outputs/robomimic/square_mh/v20m/actions/absolute_actions_normalized.npy"
ACTION_META="$ROOT/outputs/robomimic/square_mh/v20m/actions/action_metadata.json"
OBS="$ROOT/outputs/robomimic/square_mh/v20m/observations/observations_relative_pose.npy"
NEXT_OBS="$ROOT/outputs/robomimic/square_mh/v20m/observations/next_observations_relative_pose.npy"
OBS_META="$ROOT/outputs/robomimic/square_mh/v20m/observations/observation_metadata.json"
mkdir -p "$OUT/logs"

run_stage() {
  local name="$1"; shift
  for repo in "$ROOT" "$QC" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    test -z "$(git -C "$repo" status --porcelain)" || { git -C "$repo" status -sb; return 1; }
  done
  free -g > "$OUT/logs/free_before_${name}.txt"
  local cap
  cap=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  (
    cd "$QC"
    systemd-run --user --scope -p "MemoryMax=${cap}B" \
      /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
      XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline \
      PYTHONPATH="$ROOT:$QC" \
      "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
      --stage "v20n-${name}" --memory-cap-bytes "$cap" \
      --abort-json "$OUT/logs/abort_${name}.json" -- "$@"
  ) > "$OUT/logs/${name}.time.log" 2>&1
}

run_stage compile "$PY" -m py_compile \
  "$ROOT/experiments/v20n_bc_ablation.py" "$QC/main.py" "$QC/evaluation.py" \
  "$QC/agents/acfql.py" "$QC/utils/datasets.py" "$QC/envs/v20m_utils.py"

run_stage frame0_audit "$PY" "$ROOT/experiments/v20n_bc_ablation.py" frame0 \
  --output "$OUT/analysis/frame0_history.json"

COMMON=(--seed=0 --env_name=square-mh-low_dim --eval_bc_also=false \
  --offline_steps=100000 --online_steps=0 --eval_interval=50000 --save_interval=50000 \
  --eval_episodes=50 --eval_reset_seed_start=0 --robomimic_holdout_better_demos=10 \
  --discount=0.995 --horizon_length=5 --sparse=false \
  --agent=agents/acfql.py --agent.action_chunking=true --agent.actor_type=best-of-n \
  --agent.actor_num_samples=1 --agent.bc_only=true --agent.critic_mode=td \
  --agent.q_agg=mean --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.layer_norm=true --agent.alpha=100 --agent.num_qs=2)

run_stage train_delta_1f "$PY" main.py "${COMMON[@]}" \
  --run_group=v20n-square-delta-1f-s0 --save_dir="$OUT/runs/delta_1f" \
  --robomimic_canonicalize_relative_pose=true \
  --robomimic_observations="$OBS" --robomimic_next_observations="$NEXT_OBS" \
  --robomimic_observation_metadata="$OBS_META" --robomimic_two_frame_history=false

run_stage train_delta_2f "$PY" main.py "${COMMON[@]}" \
  --run_group=v20n-square-delta-2f-s0 --save_dir="$OUT/runs/delta_2f" \
  --robomimic_canonicalize_relative_pose=true \
  --robomimic_observations="$OBS" --robomimic_next_observations="$NEXT_OBS" \
  --robomimic_observation_metadata="$OBS_META" --robomimic_two_frame_history=true

run_stage train_absolute_1f "$PY" main.py "${COMMON[@]}" \
  --run_group=v20n-square-absolute-1f-s0 --save_dir="$OUT/runs/absolute_1f" \
  --robomimic_absolute_actions="$ACTIONS" --robomimic_action_metadata="$ACTION_META" \
  --robomimic_canonicalize_relative_pose=true \
  --robomimic_observations="$OBS" --robomimic_next_observations="$NEXT_OBS" \
  --robomimic_observation_metadata="$OBS_META" --robomimic_two_frame_history=false

run_stage train_absolute_2f "$PY" main.py "${COMMON[@]}" \
  --run_group=v20n-square-absolute-2f-s0 --save_dir="$OUT/runs/absolute_2f" \
  --robomimic_absolute_actions="$ACTIONS" --robomimic_action_metadata="$ACTION_META" \
  --robomimic_canonicalize_relative_pose=true \
  --robomimic_observations="$OBS" --robomimic_next_observations="$NEXT_OBS" \
  --robomimic_observation_metadata="$OBS_META" --robomimic_two_frame_history=true

find_run() {
  find "$OUT/runs/$1" -name params_100000.pkl -print -quit | sed 's#/params_100000.pkl##'
}
for condition in delta_1f delta_2f absolute_1f absolute_2f; do
  run_dir=$(find_run "$condition")
  run_stage "heldout_${condition}" "$PY" "$ROOT/experiments/v20n_bc_ablation.py" heldout \
    --run-dir "$run_dir" --checkpoint "$run_dir/params_100000.pkl" \
    --condition "$condition" --output "$OUT/analysis/${condition}_heldout.json"
done

for condition in delta_1f delta_2f absolute_1f absolute_2f; do
  run_dir=$(find_run "$condition")
  for seed in 0 1; do
    run_stage "video_${condition}_seed${seed}" "$PY" "$ROOT/experiments/v20n_bc_ablation.py" video \
      --run-dir "$run_dir" --checkpoint "$run_dir/params_100000.pkl" \
      --condition "$condition" --seed "$seed" \
      --output "$OUT/videos/${condition}_100000_seed${seed}.mp4" \
      --result-json "$OUT/videos/${condition}_100000_seed${seed}.json" \
      --first-frame-png "$OUT/videos/${condition}_100000_seed${seed}_first_frame.png"
  done
done
```

## Outputs

- First-row observations: `analysis/frame0_history.json`
- Held-out first-action errors: `analysis/{condition}_heldout.json`
- Training curves and checkpoints: `runs/{condition}/seed0/`
- Streamed 100k videos, first-frame PNGs, and episode results: `videos/`
- Stage timing, memory caps, and abort records: `logs/`
