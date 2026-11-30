# Laptop runbook: RTX 5060 Laptop GPU (sm_120)

Run from a committed checkout with the four worktrees clean. The runner scripts
resolve the repository root from their own location and honor
`GRAPHCRITIC_ROOT` when it is set. 이후 실행 스크립트도 같은 ROOT 규칙을 쓴다.

```bash
set -euo pipefail
ROOT=${GRAPHCRITIC_ROOT:-$(git rev-parse --show-toplevel)}
cd "$ROOT"
PIXI=${PIXI:-"$HOME/.pixi/bin/pixi"}
PY="$ROOT/.pixi/envs/bench/bin/python"
DQC="$ROOT/third_party/dqc"
RUN21_STAGE="$ROOT/experiments/v21_run_stage.sh"
RUN21B_STAGE="$ROOT/experiments/v21b_run_stage.sh"
CAN21="$ROOT/outputs/robomimic/can_mh/v21"
SQUARE21="$ROOT/outputs/robomimic/square_mh/v21"
```

Install the locked environment once after checkout. A fresh machine may need
the temporary Pixi build tools shown here because `egl-probe==1.0.2` builds
from source and expects CMake older than 4:

```bash
MEMORY_CAP_BYTES=$(python3 -c 'from pathlib import Path; kb=int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))); print(min(int(kb*1024*0.40),12*1024**3))')
systemd-run --user --scope -p "MemoryMax=${MEMORY_CAP_BYTES}" \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false "$PIXI" exec \
  -s 'cmake<4' -s make -s c-compiler -s cxx-compiler -- \
  "$PIXI" install -e bench --locked
```

## R1 — Recreate the v2.1 subset only

The selector also reads the v2.0f pose validation JSON. If it is not already
on the laptop, copy those two small prerequisite files from the desktop first:

```bash
DESKTOP=bench                  # replace with the desktop SSH alias
DESKTOP_ROOT=/home/url/graphcritic
for task in can square; do
  mkdir -p "$ROOT/outputs/robomimic/${task}_mh/v20f"
  rsync -a "$DESKTOP:$DESKTOP_ROOT/outputs/robomimic/${task}_mh/v20f/pose_validation.json" \
    "$ROOT/outputs/robomimic/${task}_mh/v20f/"
done
```

Run only the `select` stage. This does not run `d_theta` fitting or graph
construction:

```bash
"$RUN21_STAGE" can-select "$CAN21" -- "$PY" \
  "$ROOT/experiments/v21_gsr_composition.py" --stage select --task can
"$RUN21_STAGE" square-select "$SQUARE21" -- "$PY" \
  "$ROOT/experiments/v21_gsr_composition.py" --stage select --task square
sha256sum "$CAN21/data/gsr_subset.hdf5" "$SQUARE21/data/gsr_subset.hdf5"
```

Expected hashes:

| File | SHA-256 |
|---|---|
| Can | `8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8` |
| Square | `52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515` |

Stop if either hash differs.

## R2 — Build v2.1b graph targets and weights

`a0` audits the reused v2.1 subset and builds the local-rate graph, targets,
and weights. It does not train an actor.

```bash
"$ROOT/experiments/v21b_run.sh" a0
for task in can square; do
  graph="$ROOT/outputs/robomimic/${task}_mh/v21b/graph"
  sha256sum "$graph/graph_targets.npz" "$graph/graph_targets.json" \
    "$graph/graph_adv_weights.npy" "$graph/graph_adv_weights.json" \
    "$graph/gsr_retrieval_weights.npy" "$graph/gsr_retrieval_weights.json"
done
```

For a comparison on the desktop, run the same artifact hash command there:

```bash
cd /home/url/graphcritic
for task in can square; do
  graph="outputs/robomimic/${task}_mh/v21b/graph"
  sha256sum "$graph/graph_targets.npz" "$graph/graph_targets.json" \
    "$graph/graph_adv_weights.npy" "$graph/graph_adv_weights.json" \
    "$graph/gsr_retrieval_weights.npy" "$graph/gsr_retrieval_weights.json"
done
```

### R2′ — Reuse desktop artifacts instead

This copies the v2.1 subset and v2.1b audit/graph outputs for both tasks:

```bash
DESKTOP=bench                  # replace with the desktop SSH alias
DESKTOP_ROOT=/home/url/graphcritic
for task in can square; do
  for version in v21 v21b; do
    dest="$ROOT/outputs/robomimic/${task}_mh/$version"
    mkdir -p "$dest"
    rsync -a --info=progress2 \
      "$DESKTOP:$DESKTOP_ROOT/outputs/robomimic/${task}_mh/$version/" "$dest/"
  done
done
```

After copying, print the same R2 hashes on the laptop and compare them with the
desktop output.

## R3 — Can BC smoke run: 2,000 updates and 5 evaluation episodes

Run this only after both v2.1b graph gates pass. DQC's training loop includes
both step indices 0 and `offline_steps`; therefore `offline_steps=1999` runs
exactly 2,000 updates. The stage runner recalculates and enforces the memory
cap, sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`, records `/usr/bin/time -v`,
and applies the RSS guard.

```bash
for task in can square; do
  gates="$ROOT/outputs/robomimic/${task}_mh/v21b/graph/gates.json"
  grep -q '"passed": true' "$gates" || {
    echo "$task v2.1b graph gate failed; smoke training is blocked" >&2
    exit 4
  }
done

OUT="$ROOT/outputs/robomimic/can_mh/v21b"
SMOKE="$OUT/runs/SMOKE_BC/seed0"
GPU_LOG="$OUT/logs/can-smoke-bc-gpu-memory-mib.csv"
mkdir -p "$OUT/logs"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits --loop-ms=250 > "$GPU_LOG" &
GPU_MON_PID=$!
set +e
"$RUN21B_STAGE" can-smoke-bc "$OUT" -- "$PY" "$DQC/main.py" \
  --run_group=v21b-can-smoke-bc-s0 --seed=0 \
  --env_name=can-mh-low_dim --task_mode=robomimic --robomimic_task=can \
  --robomimic_dataset_type=mh --robomimic_protocol=absorbing_goal \
  --robomimic_dataset_path="$CAN21/data/gsr_subset.hdf5" \
  --robomimic_cache_dir="$OUT/data/cache" \
  --offline_steps=1999 --log_interval=1999 --eval_interval=1999 \
  --save_interval=1999 --eval_episodes=5 --video_episodes=0 \
  --report_success_episode_length_p50=True \
  --agent="$DQC/agents/dqc.py" --agent.batch_size=256 --agent.lr=0.0003 \
  --agent.discount=0.995 --agent.policy_chunk_size=5 --agent.num_qs=2 \
  --agent.q_agg=mean --agent.best_of_n=32 --agent.flow_steps=10 \
  --agent.actor_hidden_dims=1024,1024,1024,1024 \
  --agent.actor_layer_norm=True --agent.layer_norm=True \
  --save_dir="$SMOKE" --best_of_n_eval_values=1 --critic_mode=bc \
  --agent.backup_horizon=25 --agent.use_chunk_critic=True \
  --agent.graph_target_level=chunk --agent.bc_weight_mode=none
RUN_RC=$?
kill "$GPU_MON_PID" 2>/dev/null
wait "$GPU_MON_PID" 2>/dev/null
set -e
if (( RUN_RC != 0 )); then exit "$RUN_RC"; fi

"$PY" -c 'import csv,sys; rows=[r for r in csv.DictReader(open(sys.argv[1], newline="")) if int(float(r["step"])) == 1999]; assert rows; sec=float(rows[-1]["time/epoch_time"]); print("training_steps_per_second=%.3f (seconds_per_step=%.6f)" % (1.0/sec,sec))' \
  "$SMOKE/train.csv"
grep -a '5/5' "$OUT/logs/can-smoke-bc.time.log"
awk 'NF {v=$1+0; if (v>max) max=v} END {if (NR==0) exit 1; printf "nvidia-smi peak memory used: %d MiB\n",max}' "$GPU_LOG"
```

The `5/5` tqdm line records evaluation wall time and seconds per episode (`s/it`);
`train.csv` provides the training interval seconds per step; the `nvidia-smi`
sample file and printed maximum give peak GPU memory. Repeat this same block on
the desktop checkout to compare the smoke run.

## R4 — Run a branch pushed from the desktop

On the laptop, fetch and check out the desktop branch, update its pinned
submodules, install the locked environment, then run the desired stage:

```bash
BRANCH=your-desktop-branch  # replace with the branch pushed from the desktop
ROOT=${GRAPHCRITIC_ROOT:-$(git rev-parse --show-toplevel)}
cd "$ROOT"
PIXI=${PIXI:-"$HOME/.pixi/bin/pixi"}
git fetch origin "$BRANCH"
git switch --track -c "$BRANCH" "origin/$BRANCH"  # first checkout of this branch
git submodule update --init --recursive
MEMORY_CAP_BYTES=$(python3 -c 'from pathlib import Path; kb=int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))); print(min(int(kb*1024*0.40),12*1024**3))')
systemd-run --user --scope -p "MemoryMax=${MEMORY_CAP_BYTES}" \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false "$PIXI" exec \
  -s 'cmake<4' -s make -s c-compiler -s cxx-compiler -- \
  "$PIXI" install -e bench --locked
experiments/v21b_run.sh a0
```

If the branch is already local, use `git switch "$BRANCH"` and
`git pull --ff-only origin "$BRANCH"` instead of creating its tracking branch.
