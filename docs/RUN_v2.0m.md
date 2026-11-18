# Graph Critic v2.0m runbook

All commands use the bench environment and one process per stage. Recompute
`MemoryMax` immediately before each process; the wrapper samples the process
tree every second and records an abort JSON above 80% of the cap.

```bash
cd /home/url/graphcritic
ROOT=/home/url/graphcritic
PY="$ROOT/.pixi/envs/bench/bin/python"
OUT="$ROOT/outputs/robomimic/square_mh/v20m"
DATA=/home/url/.robomimic/square/mh/low_dim_v15.hdf5
```

## Common capped stage launcher

Use this launcher for each process stage below. It verifies all worktrees,
recomputes the memory cap, enables the one-second RSS watcher, and keeps
W&B logs offline under the v2.0m output directory.

```bash
set -euo pipefail
mkdir -p "$OUT/logs"
QC=$ROOT/third_party/qc

check_clean() {
  for REPO in "$ROOT" "$QC" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    git -C "$REPO" status -sb
    test -z "$(git -C "$REPO" status --porcelain)"
  done
}

run_stage() {
  local STAGE="$1" LOG="$2"; shift 2
  check_clean
  free -g > "$OUT/logs/free_before_${STAGE}.txt"
  local CAP
  CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v \
    env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl JAX_PLATFORMS=cuda \
      XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline WANDB_DIR="$OUT/wandb" \
      PYTHONPATH="$ROOT:$QC" \
      "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
        --stage "v20m-${STAGE}" --memory-cap-bytes "$CAP" \
        --abort-json "$OUT/logs/abort_${STAGE}_wrapper.json" -- \
        "$@" > "$OUT/logs/${LOG}.time.log" 2>&1
}
```

## Convert delta actions

This stage restores every saved demonstration state, sends its recorded action
through the robosuite 1.5.1 OSC controller, and stores the resulting goal as
position + row-major rotation-6D + gripper. It writes raw and per-dimension
min/max-normalized float32 arrays to disk.

```bash
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20m-convert-actions --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/abort_convert.json" -- \
  "$PY" "$ROOT/experiments/v20m_convert_actions.py" convert --dataset "$DATA" --output-dir "$OUT/actions"
```

## Replay validation gate

The replay restores each demo's initial state and model, then executes the
absolute actions in the OSC environment configured with
`input_type="absolute"` and `input_ref_frame="world"`. Do not start training
unless success is at least 95% and final object position error p90 is below
0.01 m.

```bash
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20m-absolute-replay --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/abort_replay.json" -- \
  "$PY" "$ROOT/experiments/v20m_convert_actions.py" replay --dataset "$DATA" --actions "$OUT/actions/absolute_actions_raw.npy" --metadata "$OUT/actions/action_metadata.json" --output "$OUT/action_replay_validation.json"
```

If the gate fails, stop. The optional diagnostic replays original delta actions
only for demos that failed absolute replay:

```bash
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20m-delta-diagnostic --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/abort_delta.json" -- \
  "$PY" "$ROOT/experiments/v20m_convert_actions.py" delta-failure-check --dataset "$DATA" --selection-json "$OUT/action_replay_validation.json" --output "$OUT/delta_failure_diagnostic.json"
```

## Revised one-step equivalence gate

The revised gate resets separate delta and absolute environments to each saved
state, then applies the corresponding action once. It compares resulting EEF
world position and quaternion angle for every transition. The absolute action
is decoded from the normalized memmap, including rotation-6D to axis-angle.
The `step-compare` and `delta-baseline` commands are separate processes. The
step gate requires position p99 below 1 mm and orientation p99 below 1 degree.
The baseline gate requires the existing absolute replay success rate to be at
least the full-dataset delta replay success rate minus 3 percentage points.

```bash
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20m-revised-step-gate --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/abort_step_gate.json" -- \
  "$PY" "$ROOT/experiments/v20m_revised_gate.py" step-compare --dataset "$DATA" --raw-actions "$OUT/actions/absolute_actions_raw.npy" --normalized-actions "$OUT/actions/absolute_actions_normalized.npy" --metadata "$OUT/actions/action_metadata.json" --phase-json "$ROOT/outputs/robomimic/square_mh/v20i/data_analysis.json" --output "$OUT/revised_step_gate.json"
```

```bash
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
systemd-run --user --scope -p "MemoryMax=${CAP}B" /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" --stage v20m-delta-baseline --memory-cap-bytes "$CAP" --abort-json "$OUT/logs/abort_delta_baseline.json" -- \
  "$PY" "$ROOT/experiments/v20m_revised_gate.py" delta-baseline --dataset "$DATA" --output "$OUT/delta_baseline.json"
```

Proceed to R1/R2 training only if both revised gates pass. If they pass, QC accepts
`--robomimic_absolute_actions`, `--robomimic_action_metadata`, and
`--robomimic_two_frame_history=True`. The v2.0h nested evaluator reads the
same flags and supports the configured proposal pool size.

## R1/R2 training after both revised gates pass

Both runs use the 10D normalized action memmap and batch-time two-frame history.
The proposal pool is four, so training evaluations rank N=4 and `eval_bc_also`
records the same actor's N=1 candidate. Each `run_stage` invocation is a fresh
process and recomputes the cap.

```bash
set -euo pipefail
DATASET_ID=robomimic:square-mh-low_dim:da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d
ACTIONS=$OUT/actions/absolute_actions_normalized.npy
ACTION_META=$OUT/actions/action_metadata.json
TARGET=$ROOT/outputs/robomimic/square_mh/v20g/graphs/v1/targets.npz
TARGET_VALUES=$ROOT/outputs/robomimic/square_mh/v20g/graphs/v1/target_values.npy
GRAPH_HASH=a79eae6ef2e67c3ef72ec7138774386034e05f375e8e9882d0c9f82fef2eccd9
WEIGHTS=$ROOT/outputs/robomimic/square_mh/v20l/weights/graph_adv.npy
WEIGHT_HASH=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["weights_content_sha256"])' "$ROOT/outputs/robomimic/square_mh/v20l/weights/graph_adv.json")

cd "$QC"
run_stage r1_train r1_train "$PY" main.py \
  --run_group=v20m-square-r1-td-s0 --seed=0 --env_name=square-mh-low_dim \
  --save_dir="$OUT/runs/R1/seed0" --eval_bc_also=true \
  --robomimic_absolute_actions="$ACTIONS" --robomimic_action_metadata="$ACTION_META" \
  --robomimic_two_frame_history=true \
  --offline_steps=300000 --online_steps=0 --eval_interval=25000 --save_interval=25000 \
  --eval_episodes=50 --discount=0.995 --horizon_length=5 --sparse=false \
  --agent=agents/acfql.py --agent.action_chunking=true --agent.actor_type=best-of-n \
  --agent.actor_num_samples=4 --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.layer_norm=true --agent.alpha=100 --agent.num_qs=2 --agent.q_agg=mean \
  --agent.critic_mode=td --agent.bc_weight_mode=none

run_stage r2_train r2_train "$PY" main.py \
  --run_group=v20m-square-r2-graph-awr-s0 --seed=0 --env_name=square-mh-low_dim \
  --save_dir="$OUT/runs/R2/seed0" --eval_bc_also=true \
  --robomimic_absolute_actions="$ACTIONS" --robomimic_action_metadata="$ACTION_META" \
  --robomimic_two_frame_history=true \
  --graph_targets="$TARGET" --graph_target_values="$TARGET_VALUES" \
  --graph_dataset_id="$DATASET_ID" --graph_expected_hash="$GRAPH_HASH" \
  --bc_weights="$WEIGHTS" --bc_weight_expected_hash="$WEIGHT_HASH" \
  --bc_weight_dataset_id="$DATASET_ID" \
  --offline_steps=300000 --online_steps=0 --eval_interval=25000 --save_interval=25000 \
  --eval_episodes=50 --discount=0.995 --horizon_length=5 --sparse=false \
  --agent=agents/acfql.py --agent.action_chunking=true --agent.actor_type=best-of-n \
  --agent.actor_num_samples=4 --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.layer_norm=true --agent.alpha=100 --agent.num_qs=2 --agent.q_agg=mean \
  --agent.critic_mode=graph --agent.graph_target_unit=steps \
  --agent.graph_target_kind=discounted --agent.graph_target_gamma=0.995 \
  --agent.bc_weight_mode=graph_adv
cd "$ROOT"
```

## Paired nested N evaluations

Run one checkpoint per capped process for each run at 200k, 250k, and 300k.
The checkpoint's saved actor creates a deterministic four-proposal batch;
the evaluator uses its nested prefixes N=1 and N=4 with reset seeds 0–49.

```bash
for RUN in R1 R2; do
  RUN_DIR=$(find "$OUT/runs/$RUN/seed0" -name flags.json -printf '%h\n' | head -1)
  LABEL=td
  test "$RUN" != R2 || LABEL=graph
  for STEP in 200000 250000 300000; do
    run_stage "${RUN,,}_eval_${STEP}" "${RUN,,}_eval_${STEP}" "$PY" \
      "$ROOT/experiments/v20h_nsweep_eval.py" \
        --run-dir "$RUN_DIR" --checkpoint "$RUN_DIR/params_${STEP}.pkl" \
        --checkpoint-step "$STEP" --run-label "$LABEL" --seed 0 --episodes 50 \
        --candidate-counts 1 4 \
        --output "$OUT/eval/${RUN,,}_step_${STEP}.json"
  done
done
```

## Evaluation-path diagnostics after the revised gate

If training is stopped because the BC-candidate curve is unexpectedly low,
run these one-process diagnostics in order. Each command uses the same capped
`run_stage` helper defined at the top of this runbook. The data replay selects
50 demonstrations with NumPy seed 0 and runs the five normalized actions in
each chunk through QC's `AbsoluteActionHistoryWrapper`.

```bash
set -euo pipefail
DIAG=$ROOT/experiments/v20m_eval_path_diagnostics.py
run_stage eval_wrapper_replay eval_wrapper_replay "$PY" "$DIAG" replay \
  --demos 50 --output "$OUT/eval_diagnostics/data_replay_50.json"
run_stage controller_config controller_config "$PY" "$DIAG" controller \
  --output "$OUT/eval_diagnostics/controller_config.json"
run_stage restore_path restore_path "$PY" "$DIAG" decode --count 1000 \
  --output "$OUT/eval_diagnostics/decode_compare_1000.json"
run_stage history_path history_path "$PY" "$DIAG" history \
  --output "$OUT/eval_diagnostics/history_compare.json"
run_stage latest_policy_output latest_policy_output "$PY" "$DIAG" policy \
  --checkpoint "$OUT/runs/R1/seed0/qc/v20m-square-r1-td-s0/square-mh-low_dim/sd00020261118_185656/params_175000.pkl" \
  --seeds 10 --output "$OUT/eval_diagnostics/policy_reset_10.json"
```

The replay output records each selected demonstration's success and executed
length. The config, decoder, history, and checkpoint-output JSON files retain
the corresponding per-component comparisons and summary values.

## Restart after relative-quaternion hemisphere correction

The diagnosis found hand-relative pose differences between HDF5 observations
and simulator observations. Robosuite 1.5.1 uses an EEF-site position with an
EEF-body xyzw quaternion, while relative fields were stored with small numeric
differences and occasional quaternion sign flips. The preparation stage below
rebuilds relative position and quaternion from the row's EEF and object world
poses and writes both observation arrays to disk. QC and the nested evaluator
read them as memmaps; the live wrapper applies the same transform. This
continuation uses new run directories so the stopped R1 and its partial
checkpoint remain intact. Run the 50-demo wrapper replay and three-demo
history comparison first; the graph target and AWR weights stay the same
because row order and row count are unchanged.

```bash
run_stage evalfix_prepare_observations evalfix_prepare_observations "$PY" \
  "$ROOT/experiments/v20m_eval_path_diagnostics.py" prepare-observations \
  --output "$OUT/observations/observation_metadata.json"
run_stage evalfix_replay evalfix_replay "$PY" \
  "$ROOT/experiments/v20m_eval_path_diagnostics.py" replay \
  --demos 50 --output "$OUT/eval_diagnostics/evalfix_data_replay_50.json"
run_stage evalfix_history evalfix_history "$PY" \
  "$ROOT/experiments/v20m_eval_path_diagnostics.py" history \
  --output "$OUT/eval_diagnostics/evalfix_history_compare.json"
```

Train from scratch with the same v2.0m settings and the canonicalized
observation flag. The new run groups preserve the stopped original R1.

```bash
cd "$QC"
run_stage r1_evalfix_train r1_evalfix_train "$PY" main.py \
  --run_group=v20m-square-r1-td-evalfix-s0 --seed=0 --env_name=square-mh-low_dim \
  --save_dir="$OUT/runs/R1_evalfix/seed0" --eval_bc_also=true \
  --robomimic_absolute_actions="$ACTIONS" --robomimic_action_metadata="$ACTION_META" \
  --robomimic_two_frame_history=true --robomimic_canonicalize_relative_pose=true \
  --robomimic_observations="$OUT/observations/observations_relative_pose.npy" \
  --robomimic_next_observations="$OUT/observations/next_observations_relative_pose.npy" \
  --robomimic_observation_metadata="$OUT/observations/observation_metadata.json" \
  --offline_steps=300000 --online_steps=0 --eval_interval=25000 --save_interval=25000 \
  --eval_episodes=50 --discount=0.995 --horizon_length=5 --sparse=false \
  --agent=agents/acfql.py --agent.action_chunking=true --agent.actor_type=best-of-n \
  --agent.actor_num_samples=4 --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.layer_norm=true --agent.alpha=100 --agent.num_qs=2 --agent.q_agg=mean \
  --agent.critic_mode=td --agent.bc_weight_mode=none

run_stage r2_evalfix_train r2_evalfix_train "$PY" main.py \
  --run_group=v20m-square-r2-graph-awr-evalfix-s0 --seed=0 --env_name=square-mh-low_dim \
  --save_dir="$OUT/runs/R2_evalfix/seed0" --eval_bc_also=true \
  --robomimic_absolute_actions="$ACTIONS" --robomimic_action_metadata="$ACTION_META" \
  --robomimic_two_frame_history=true --robomimic_canonicalize_relative_pose=true \
  --robomimic_observations="$OUT/observations/observations_relative_pose.npy" \
  --robomimic_next_observations="$OUT/observations/next_observations_relative_pose.npy" \
  --robomimic_observation_metadata="$OUT/observations/observation_metadata.json" \
  --graph_targets="$TARGET" --graph_target_values="$TARGET_VALUES" \
  --graph_dataset_id="$DATASET_ID" --graph_expected_hash="$GRAPH_HASH" \
  --bc_weights="$WEIGHTS" --bc_weight_expected_hash="$WEIGHT_HASH" \
  --bc_weight_dataset_id="$DATASET_ID" \
  --offline_steps=300000 --online_steps=0 --eval_interval=25000 --save_interval=25000 \
  --eval_episodes=50 --discount=0.995 --horizon_length=5 --sparse=false \
  --agent=agents/acfql.py --agent.action_chunking=true --agent.actor_type=best-of-n \
  --agent.actor_num_samples=4 --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.layer_norm=true --agent.alpha=100 --agent.num_qs=2 --agent.q_agg=mean \
  --agent.critic_mode=graph --agent.graph_target_unit=steps \
  --agent.graph_target_kind=discounted --agent.graph_target_gamma=0.995 \
  --agent.bc_weight_mode=graph_adv
cd "$ROOT"
```

```bash
for RUN in R1_evalfix R2_evalfix; do
  RUN_DIR=$(find "$OUT/runs/$RUN/seed0" -name flags.json -printf '%h\n' | head -1)
  LABEL=td
  test "$RUN" != R2_evalfix || LABEL=graph
  for STEP in 200000 250000 300000; do
    run_stage "${RUN,,}_${STEP}" "${RUN,,}_${STEP}" "$PY" \
      "$ROOT/experiments/v20h_nsweep_eval.py" \
        --run-dir "$RUN_DIR" --checkpoint "$RUN_DIR/params_${STEP}.pkl" \
        --checkpoint-step "$STEP" --run-label "$LABEL" --seed 0 --episodes 50 \
        --candidate-counts 1 4 \
        --output "$OUT/eval/${RUN,,}_step_${STEP}.json"
  done
done
```

The nested evaluator reads the memmap paths and pose-reconstruction flag from
each saved `flags.json`.
