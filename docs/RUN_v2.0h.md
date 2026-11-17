# v2.0h robomimic candidate-count sweep

Evaluation only. The sweep reads v2.0g Square and v2.0f Can checkpoints; it
does not modify those runs or train a model. Results go under
`outputs/robomimic/{square,can}_mh/v20h_nsweep/`.

## Evaluation method

For each run/checkpoint process, each of the 50 episodes uses reset seed
0–49. At every action decision, the evaluator creates one deterministic batch
of 32 flow-noise proposals and reuses its prefixes for N={1,4,8,32}. Thus the
candidate sets are nested at the same episode and decision index. The
checkpoint's QC scoring rule is used verbatim: graph maximizes
`-max(softplus(Q heads))`; TD uses its saved `q_agg` best-of-N rule. N=1 is
the first unranked BC proposal. Each N is rolled out from the same reset seed;
later states can differ because the selected actions differ.

The per-decision Qhat range is the max-minus-min of the sampler's exact
selection score among the first N candidates. Ensemble disagreement is the
absolute difference between the first two raw critic-head outputs for the
selected proposal. JSON outputs include episode-level and pooled decision
summaries plus per-episode success/length rows for paired comparisons.

## Memory-capped runner

Run from `/home/url/graphcritic`. Before every process, verify all four
worktrees are clean and recalculate the cap. The cap is
`min(40% × MemAvailable, 12 GiB)`. Each stage gets its own systemd scope,
one-second process-tree RSS watcher with an 80%-of-cap abort record, and
`/usr/bin/time -v`. Do not run two stages concurrently.

```bash
set -euo pipefail
ROOT=/home/url/graphcritic
PY=$ROOT/.pixi/envs/bench/bin/python
cd "$ROOT"

run_sweep() {
  local task="$1" run="$2" step="$3" run_dir="$4"
  local OUT="$ROOT/outputs/robomimic/${task}_mh/v20h_nsweep"
  local NAME="${run}_step_${step}"
  mkdir -p "$OUT/logs" "$OUT/eval"
  git -C "$ROOT" status -sb
  git -C "$ROOT/third_party/qc" status -sb
  git -C "$ROOT/third_party/fql" status -sb
  git -C "$ROOT/third_party/dqc" status -sb
  test -z "$(git -C "$ROOT" status --porcelain)"
  test -z "$(git -C "$ROOT/third_party/qc" status --porcelain)"
  test -z "$(git -C "$ROOT/third_party/fql" status --porcelain)"
  test -z "$(git -C "$ROOT/third_party/dqc" status --porcelain)"
  free -g | tee -a "$OUT/logs/free_before_${NAME}.txt"
  local CAP
  CAP=$("$PY" experiments/v20_memory.py --record "$OUT/logs/memory_caps.jsonl" --print-cap)
  systemd-run --user --scope -p "MemoryMax=${CAP}B" \
    /usr/bin/time -v env MUJOCO_GL=egl JAX_PLATFORMS=cuda \
    XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH="$ROOT:$ROOT/third_party/qc" \
    "$PY" experiments/v19_run_with_watch.py \
      --stage "v20h-${task}-${NAME}" --memory-cap-bytes "$CAP" \
      --abort-json "$OUT/logs/memory_abort_${NAME}.json" -- \
      "$PY" experiments/v20h_nsweep_eval.py \
        --run-dir "$run_dir" --checkpoint "$run_dir/params_${step}.pkl" \
        --checkpoint-step "$step" --run-label "$run" --seed 0 --episodes 50 \
        --output "$OUT/eval/${NAME}.json" \
    > "$OUT/logs/${NAME}.time.log" 2>&1
}

SQ=/home/url/graphcritic/outputs/robomimic/square_mh/v20g/runs
run_sweep square td 200000 "$SQ/QC_td/seed0/qc/v20g-square-qc-td-s0/square-mh-low_dim/sd00020261116_213202"
run_sweep square td 250000 "$SQ/QC_td/seed0/qc/v20g-square-qc-td-s0/square-mh-low_dim/sd00020261116_213202"
run_sweep square td 300000 "$SQ/QC_td/seed0/qc/v20g-square-qc-td-s0/square-mh-low_dim/sd00020261116_213202"
run_sweep square graph 200000 "$SQ/QC_graph/seed0/qc/v20g-square-qc-graph-v1-s0/square-mh-low_dim/sd00020261117_002805"
run_sweep square graph 250000 "$SQ/QC_graph/seed0/qc/v20g-square-qc-graph-v1-s0/square-mh-low_dim/sd00020261117_002805"
run_sweep square graph 300000 "$SQ/QC_graph/seed0/qc/v20g-square-qc-graph-v1-s0/square-mh-low_dim/sd00020261117_002805"

CAN=/home/url/graphcritic/outputs/robomimic/can_mh/v20f/runs
run_sweep can td 150000 "$CAN/QC_td/seed0/qc/v20f-can-qc-td-s0/can-mh-low_dim/sd00020261116_125641"
run_sweep can td 300000 "$CAN/QC_td/seed0/qc/v20f-can-qc-td-s0/can-mh-low_dim/sd00020261116_125641"
run_sweep can graph 150000 "$CAN/QC_graph/seed0/qc/v20f-can-qc-graph-s0/can-mh-low_dim/sd00020261116_150830"
run_sweep can graph 300000 "$CAN/QC_graph/seed0/qc/v20f-can-qc-graph-s0/can-mh-low_dim/sd00020261116_150830"
```

The sequence is Square first, then Can. Every `run_sweep` invocation is one
separate process and writes a distinct result JSON and resource log. If a
process is stopped by the RSS watcher, retain its abort record and do not
interpret a partial JSON as a completed sweep.
