# v2.0j reproduction commands

The run reads the existing v2.0i Square rollout archives, the Square MH
dataset, and the v2.0g 250k graph/TD checkpoints. It creates only
`outputs/robomimic/square_mh/v20j/`; no training or checkpoint writes occur.

Run one stage at a time, in this order: A2, A1, A3 graph, A3 TD. Before every
stage, verify that root, QC, FQL, and DQC are clean. A1 compares the first
decision at the shared reset observation; the later v2.0i phase-label
divergence is reported only as context because those rollout states have
already separated. N=1 and candidate 0 use the same folded proposal-noise key,
while any batch-inference numeric difference is measured and reported. The Python process has a
one-second psutil process-tree RSS watcher that writes an abort JSON and sends
SIGTERM above 80% of its stage cap. The systemd scope is the hard memory cap.

```bash
cd /home/url/graphcritic
BENCH_PY=/home/url/graphcritic/.pixi/envs/bench/bin/python

check_clean() {
  test -z "$(git -C /home/url/graphcritic status --porcelain)" || return 1
  test -z "$(git -C /home/url/graphcritic/third_party/qc status --porcelain)" || return 1
  test -z "$(git -C /home/url/graphcritic/third_party/fql status --porcelain)" || return 1
  test -z "$(git -C /home/url/graphcritic/third_party/dqc status --porcelain)" || return 1
}

run_stage() {
  stage="$1"
  method="$2"
  check_clean || { echo "A repository is dirty; stop before the experiment."; return 1; }
  available_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  cap_bytes=$((available_kib * 1024 * 40 / 100))
  cap_limit=$((12 * 1024 * 1024 * 1024))
  if [ "$cap_bytes" -gt "$cap_limit" ]; then cap_bytes="$cap_limit"; fi
  mkdir -p outputs/robomimic/square_mh/v20j/logs
  args=("$stage" --memory-cap-bytes "$cap_bytes"
        --abort-json "outputs/robomimic/square_mh/v20j/logs/${stage}_${method:-all}_memory_abort.json")
  if [ -n "$method" ]; then args+=(--method "$method"); fi
  systemd-run --user --scope -p "MemoryMax=${cap_bytes}B" -- \
    /usr/bin/time -v -o "outputs/robomimic/square_mh/v20j/logs/${stage}_${method:-all}.time.log" \
    env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl \
    PYTHONPATH=/home/url/graphcritic:/home/url/graphcritic/third_party/qc \
    "$BENCH_PY" experiments/v20j_grasp_analysis.py "${args[@]}" \
    > "outputs/robomimic/square_mh/v20j/logs/${stage}_${method:-all}.log" 2>&1
}

run_stage a2 ""
run_stage a1 ""
run_stage a3 graph
run_stage a3 td
```

`a2_out_of_distribution.json` contains the data LOO baseline and the three
rollout conditions. `a1_divergence.json` contains paired-seed candidate and
relative-state summaries. `a3_graph.json` and `a3_td.json` contain the
checkpoint forward-pass comparisons and graph-cost transition summaries.
