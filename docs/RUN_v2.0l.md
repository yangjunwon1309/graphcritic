# v2.0l Square graph-advantage BC and policy videos

Run from `/home/url/graphcritic`. New files go under
`outputs/robomimic/square_mh/v20l/`; v2.0g and v2.0k checkpoints and results
are read-only inputs.

Before every stage, require clean root, QC, FQL, and DQC worktrees, record
`free -g`, and recompute `MemoryMax=min(40% × MemAvailable, 12 GiB)`. Run one
process at a time in a new systemd user scope, wrapped with `/usr/bin/time -v`
and `experiments/v19_run_with_watch.py` (one-second recursive psutil RSS
watch; terminate above 80% and write an abort JSON). Set
`XLA_PYTHON_CLIENT_PREALLOCATE=false`; use `.pixi/envs/bench/bin/python`.
Training loads row-aligned float32 weights through a read-only memmap.
Video frames are copied into contiguous `uint8` RGB arrays and joined along
axis 1. Render N=1 and N=4 in separate sequential episodes, with only one EGL
environment live at a time. Write each annotated panel frame to disk as it is
rendered; after both environments close, stream matching frame pairs to the
imageio H.264 writer. Save the first composite as a PNG alongside each movie.

## Common stage launcher

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
QC=$ROOT/third_party/qc
PY=$ROOT/.pixi/envs/bench/bin/python
OUT=$ROOT/outputs/robomimic/square_mh/v20l
mkdir -p "$OUT/logs"

check_clean() {
  for repo in "$ROOT" "$QC" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    git -C "$repo" status -sb
    test -z "$(git -C "$repo" status --porcelain)"
  done
}

run_stage() {
  local stage="$1" logfile="$2"; shift 2
  check_clean
  free -g | tee -a "$OUT/logs/free_before_${stage}.txt"
  local cap
  cap=$("$PY" "$ROOT/experiments/v20_memory.py" \
    --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    /usr/bin/time -v env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$QC" \
    "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
      --stage "v20l-${stage}" --memory-cap-bytes "$cap" \
      --abort-json "$OUT/logs/memory_abort_${stage}_wrapper.json" -- \
      "$@" > "$OUT/logs/${logfile}.time.log" 2>&1
}

run_p0_weights() {
  check_clean
  free -g | tee "$OUT/logs/free_before_p0_weights.txt"
  local cap
  cap=$("$PY" "$ROOT/experiments/v20_memory.py" \
    --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${cap}B" \
    /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false \
    PYTHONPATH="$ROOT:$QC" \
    "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
      --stage v20l-p0-weights --memory-cap-bytes "$cap" \
      --abort-json "$OUT/logs/memory_abort_p0_weights_wrapper.json" -- \
      "$PY" "$ROOT/experiments/v20l_adv_weights.py" \
        --memory-cap-bytes "$cap" \
        --abort-json "$OUT/logs/memory_abort_p0_weights.json" \
    > "$OUT/logs/p0_weights.time.log" 2>&1
}
```

## P0 weights

```bash
run_p0_weights
```

P0 reads Square QC rows, v2.0g Square V1 full
graph costs, and v2.0i phase labels. It writes `weights/graph_adv.npy`, its
metadata sidecar, and `weights/d2.json`.

## P1 training

Use the existing v2.0g Square V1 discounted h=5 target, γ=0.995, and target
memmap. The weighted actor uses `exp(0.2 A)` without normalization; the graph
critic objective and best-of-32 evaluation are unchanged.

```bash
TARGET=$ROOT/outputs/robomimic/square_mh/v20g/graphs/v1/targets.npz
TARGET_VALUES=$ROOT/outputs/robomimic/square_mh/v20g/graphs/v1/target_values.npy
DATASET_ID=robomimic:square-mh-low_dim:da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d
GRAPH_HASH=a79eae6ef2e67c3ef72ec7138774386034e05f375e8e9882d0c9f82fef2eccd9
WEIGHTS=$OUT/weights/graph_adv.npy
WEIGHT_HASH=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["weights_content_sha256"])' "$OUT/weights/graph_adv.json")

check_clean
free -g | tee "$OUT/logs/free_before_p1_train.txt"
CAP=$("$PY" "$ROOT/experiments/v20_memory.py" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
cd "$QC"
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
  XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$QC" \
  "$PY" "$ROOT/experiments/v19_run_with_watch.py" \
    --stage v20l-square-p1-train --memory-cap-bytes "$CAP" \
    --abort-json "$OUT/logs/memory_abort_p1_train_wrapper.json" -- \
    "$PY" main.py --run_group=v20l-square-qc-graph-awr-s0 --seed=0 \
      --env_name=square-mh-low_dim --save_dir="$OUT/runs/AWR/seed0" \
      --graph_targets="$TARGET" --graph_target_values="$TARGET_VALUES" \
      --graph_dataset_id="$DATASET_ID" --graph_expected_hash="$GRAPH_HASH" \
      --bc_weights="$WEIGHTS" --bc_weight_expected_hash="$WEIGHT_HASH" \
      --bc_weight_dataset_id="$DATASET_ID" --eval_bc_also=true \
      --offline_steps=300000 --online_steps=0 --eval_interval=25000 \
      --save_interval=25000 --eval_episodes=50 --discount=0.995 \
      --horizon_length=5 --sparse=false --agent=agents/acfql.py \
      --agent.action_chunking=true --agent.actor_type=best-of-n \
      --agent.actor_num_samples=32 --agent.batch_size=256 --agent.lr=0.0003 \
      --agent.layer_norm=true --agent.alpha=100 --agent.num_qs=2 \
      --agent.q_agg=mean --agent.critic_mode=graph \
      --agent.graph_target_unit=steps --agent.graph_target_kind=discounted \
      --agent.graph_target_gamma=0.995 --agent.bc_weight_mode=graph_adv \
  > "$OUT/logs/p1_train.time.log" 2>&1
cd "$ROOT"
```

## Nested N evaluations

Locate the run directory containing the new AWR `flags.json`, then run one
checkpoint per freshly capped process:

```bash
RUN_DIR=$(find "$OUT/runs/AWR/seed0" -name flags.json -printf '%h\n' | head -1)
for STEP in 250000 300000; do
  run_stage "nsweep_${STEP}" "nsweep_${STEP}" "$PY" \
    "$ROOT/experiments/v20h_nsweep_eval.py" \
      --run-dir "$RUN_DIR" --checkpoint "$RUN_DIR/params_${STEP}.pkl" \
      --checkpoint-step "$STEP" --run-label graph --seed 0 --episodes 50 \
      --candidate-counts 1 4 32 --output "$OUT/eval/awr_step_${STEP}.json"
done
```

## Paired policy videos

Each invocation is a separate capped process. For the v2.0g video, use the
existing graph V1 run directory and `params_250000.pkl`. For AWR, choose the
checkpoint with the highest training-curve policy success among 225k, 250k,
275k, and 300k (ties: latest step); record that selection rule and result.
Use seeds 5, 6, 8, and 0. Each output is one 512×256 H.264 video with N=1 and
N=4 agentview panels at 256×256, 20 fps. Both panels use the same deterministic
four-proposal batch at each decision; N=1 takes proposal zero and N=4 selects
from the full prefix. Render and save one panel episode at a time, close its
EGL environment, then render the other episode. Read one frame from each
temporary panel sequence at a time, concatenate with `axis=1`, and stream it
using `imageio.get_writer(path, fps=20, codec='libx264',
pixelformat='yuv420p', ffmpeg_params=['-preset','veryfast'])`. This keeps only
one EGL renderer live and does not buffer a full episode in memory. Save the
first composite frame to a sibling `_first_frame.png` file.

```bash
V20G_RUN=$ROOT/outputs/robomimic/square_mh/v20g/runs/QC_graph/seed0/qc/v20g-square-qc-graph-v1-s0/square-mh-low_dim/sd00020261117_002805
V20L_RUN=$(find "$OUT/runs/AWR/seed0" -name flags.json -printf '%h\n' | head -1)
V20L_STEP=<selected-step>
for SEED in 5 6 8 0; do
  run_stage "video_v20g_seed${SEED}" "video_v20g_seed${SEED}" "$PY" \
    "$ROOT/experiments/v20l_policy_video.py" --run-dir "$V20G_RUN" \
      --checkpoint "$V20G_RUN/params_250000.pkl" --checkpoint-step 250000 \
      --condition v20g_graph_v1 --seed "$SEED" \
      --output "$OUT/videos/v20g_graph_v1_250000_seed${SEED}.mp4" \
      --first-frame-output "$OUT/videos/v20g_graph_v1_250000_seed${SEED}_first_frame.png" \
      --result-json "$OUT/videos/v20g_graph_v1_250000_seed${SEED}.json"
  run_stage "video_v20l_seed${SEED}" "video_v20l_seed${SEED}" "$PY" \
    "$ROOT/experiments/v20l_policy_video.py" --run-dir "$V20L_RUN" \
      --checkpoint "$V20L_RUN/params_${V20L_STEP}.pkl" --checkpoint-step "$V20L_STEP" \
      --condition v20l_graph_adv --seed "$SEED" \
      --output "$OUT/videos/v20l_graph_adv_${V20L_STEP}_seed${SEED}.mp4" \
      --first-frame-output "$OUT/videos/v20l_graph_adv_${V20L_STEP}_seed${SEED}_first_frame.png" \
      --result-json "$OUT/videos/v20l_graph_adv_${V20L_STEP}_seed${SEED}.json"
done
```
