#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=${GRAPHCRITIC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
BENCH_PY=$ROOT/.pixi/envs/bench/bin/python
WATCH=$ROOT/experiments/v21t_th_gc_eval_watch_pss.py
MEMORY=$ROOT/experiments/v21t_th_gc_eval_memory.py
OUT=$ROOT/outputs/kitchen/v21k
MANIFEST=$ROOT/experiments/kitchen_env/pixi.toml

[[ $# -ge 2 ]] || { echo "usage: $0 STAGE COMMAND [ARGS...]" >&2; exit 2; }
STAGE=$1
shift

assert_clean() {
  for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
    if [[ -n $(git -C "$REPO" status --porcelain) ]]; then
      echo "dirty worktree blocks stage: $REPO" >&2
      git -C "$REPO" status -sb >&2
      return 3
    fi
  done
  [[ $(git -C "$ROOT" branch --show-current) == v2.1k-eda ]] || {
    echo "root branch is not v2.1k-eda" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/qc" rev-parse HEAD) == d2d62340b7dc3149f04a640870352f95ca5ab1e8 ]] || {
    echo "QC must remain at d2d6234" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/fql" rev-parse HEAD) == e8cd16eb490332924dfa2492097219f181765933 ]] || {
    echo "FQL pointer mismatch" >&2; return 3;
  }
  [[ $(git -C "$ROOT/third_party/dqc" rev-parse HEAD) == f9ba3c71e479cac163e34de3a9f69f19813de4fd ]] || {
    echo "DQC must remain at f9ba3c7" >&2; return 3;
  }
}

assert_clean
mkdir -p "$OUT/logs"
for REPO in "$ROOT" "$ROOT/third_party/qc" "$ROOT/third_party/fql" "$ROOT/third_party/dqc"; do
  git -C "$REPO" status -sb
done > "$OUT/logs/${STAGE}.clean-start.txt"
free -b > "$OUT/logs/${STAGE}.free-before.txt"
CAP=$($BENCH_PY "$MEMORY" --record "$OUT/logs/memory_caps.jsonl" --print-cap)
ABORT=$OUT/logs/${STAGE}.memory-abort.json
METRICS=$OUT/logs/${STAGE}.memory.json
TIME_LOG=$OUT/logs/${STAGE}.time-v.txt

set +e
systemd-run --user --scope -p "MemoryMax=${CAP}B" \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= \
      MUJOCO_GL=egl GRAPHCRITIC_ROOT="$ROOT" \
      PYTHONPATH="$ROOT:$ROOT/third_party/qc:$ROOT/third_party/dqc:$ROOT/third_party/fql" \
      MINARI_DATASETS_PATH="${MINARI_DATASETS_PATH:-$HOME/.minari/datasets}" \
      KITCHEN_MANIFEST="$MANIFEST" KITCHEN_ROOT="$ROOT" \
      "$BENCH_PY" "$WATCH" --stage "$STAGE" --memory-cap-bytes "$CAP" \
        --abort-json "$ABORT" --metrics-json "$METRICS" -- \
        /usr/bin/time -v env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu \
          CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl GRAPHCRITIC_ROOT="$ROOT" \
          PYTHONPATH="$ROOT:$ROOT/third_party/qc:$ROOT/third_party/dqc:$ROOT/third_party/fql" \
          MINARI_DATASETS_PATH="${MINARI_DATASETS_PATH:-$HOME/.minari/datasets}" \
          KITCHEN_MANIFEST="$MANIFEST" KITCHEN_ROOT="$ROOT" \
          "$@" > "$TIME_LOG" 2>&1
STATUS=$?
set -e
printf '%s\n' "$STATUS" > "$OUT/logs/${STAGE}.exit-code"
if [[ $STATUS -ne 0 ]]; then
  cat "$TIME_LOG" >&2
  exit "$STATUS"
fi
printf '%s\n' "$METRICS"
