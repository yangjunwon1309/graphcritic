# Graph Critic v2.1 — GSR composition gates (Can WO20, Square WO50)

Date: 2026-11-29  
Branch: `quasi_develop`; QC and FQL unchanged; DQC fork `graph-critic`

## Scope and gate outcome

Both tasks completed the A0 data, dθ, graph, target, and weight audits. The
held-out dθ chunk-constraint violation rates exceeded the 5% gate for Can
(70.50%) and Square (61.42%). Per the requested stop rule, none of the six
BC, GSR-weighted BC, or graph+AWR actor runs were started. No actor evaluation
or existing-run reevaluation was done.

The workflow uses the requested compositions: all worse demos plus a
seed-0-selected fraction of okay demos, with no better demos. The GSR paper
names Can `Worse-Okay20` and Nut Assembly `Worse-Okay50`, separately from its
Worse-Better variants; the 20%/50% fraction is of okay demos. This follows
the prompt's mapping of Square MH to the paper's Nut Assembly setup. The paper
reports image-based results; these MH experiments use low-dimensional inputs
and are not direct comparisons. [GSR paper, Sections V-A and IV-C, Table I
and Table IV](https://arxiv.org/html/2407.15403).

For retrieval, this workflow implemented the explicitly requested
`S(u,v)=-||f(u)-f(v)||/τ_v`, with `τ_v` the mean one-step feature distance
among the M nearest nodes. The paper's Equation 7 writes a symmetric
normalization using tolerances at both `u` and `v`; the computed weights here
follow the task's one-sided `τ_v` formula. Table IV gives `β₁=2, β₂=1,
α=1` for Can and `β₁=2, β₂=0.33, α=1` for Nut Assembly. Its `α` is recorded
but unused because GSR augmented edges were excluded. The paper does not
specify M or K; K=16 follows the request, and M=16 is the workflow's recorded
fallback.

## 1. G0 — source masks and selected subsets

Sources are robomimic v1.5 MH low-dimensional HDF5 files. The required filter
keys were present and partitioned all 300 demonstrations into 100 better,
100 okay, and 100 worse demos. Demo IDs selected with NumPy `default_rng(0)`
are stored in the linked `g0_selection.json` files; no better demos were
selected. Lengths and frame counts below are p0 / p10 / p50 / p90 / p100;
first-success and success-tail summaries are over successful demos.

| Task | Source SHA256 | Source demos / rows | Source length | Source successes | Source first success | Source tail | Selected composition / rows | Selected length | Selected first success / tail | Subset SHA256 |
|---|---|---:|---|---:|---|---|---|---|---|---|
| Can WO20 | `c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7` | 300 / 62,756 | 98 / 119.9 / 178 / 310.3 / 1,050 | 300/300 | 114.9 / 173 / 305.3 | 4 / 4 / 4 | 100 worse + 20 okay = 120 demos / 34,402 rows | 123 / 164.7 / 255 / 445.5 / 1,050 | 159.7 / 250 / 440.5; tail 4 / 4 / 4 | `8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8` |
| Square WO50 | `da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d` | 300 / 80,731 | 123 / 154.9 / 239.5 / 396.9 / 1,051 | 300/300 | 149 / 234.5 / 391.9 | 4 / 4 / 4 | 100 worse + 50 okay = 150 demos / 48,765 rows | 151 / 202.6 / 290.5 / 489.5 / 1,051 | 196.7 / 285.5 / 484.4; tail 4 / 4 / 4 | `52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515` |

Source paths: Can `/home/url/.robomimic/can/mh/low_dim_v15.hdf5`; Square
`/home/url/.robomimic/square/mh/low_dim_v15.hdf5`.

Neither source task had failed trajectories, so the failed-demo first-movement
fractions are not defined (0 failed demos in each source and selected set).
Per-quality demo and transition counts, and the complete sorted selected ID
lists, are in [Can G0](../outputs/robomimic/can_mh/v21/g0_selection.json)
and [Square G0](../outputs/robomimic/square_mh/v21/g0_selection.json).
The subset HDF5 files are `outputs/robomimic/{can,square}_mh/v21/data/gsr_subset.hdf5`.

## 2. G1–G2 — absorbing-goal protocol and dθ gate

For each selected demo, the first positive reward transition `j*` defines the
first goal observation `g=j*+1`. Goal tails use `masks=0`; terminals and
`valids=0` occur once per demo at the final row. Targets use γ=0.995 and
H=5. `k≤5` includes the goal-start rows at k=0. Direct target errors below
are exact on the generated row-aligned target arrays; the DQC sampler's
critic-valid direct rows were also checked separately.

| Task | Goal rows = masks==0 | Goal rows in failures | Terminals / valids==0 | k≤5 starts | Critic-valid k≤5 starts | Sampler max error vs γᵏ | Graph direct max error | Continuation exponent max error | Goal starts y=1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Can WO20 | 483 = 483 | 0 | 120 / 120 | 1,083 | 483 | 0 | 0 | 1.17e−5 | Yes |
| Square WO50 | 606 = 606 | 0 | 150 / 150 | 1,356 | 606 | 0 | 0 | 1.17e−5 | Yes |

Each task has more than zero direct starts; the sampler-valid direct targets
match γᵏ exactly, goal starts have y=1, and graph continuation exponent error
is below 1e−3. Complete h=5 critic-valid rows are 33,802 for Can and 48,015
for Square. All graph-loss rows are from the selected subset; there are no
held-out graph-loss demos.

The QRL+IQE dθ model used the v2.0f training recipe, 20,000 updates, and
selected-subset data only. The within-subset demo holdout is used only for
the chunk constraint gate.

| Task | dθ train demos / chunks | dθ held-out demos / chunks | Violation rate (`d>6.25`) | Held-out distance p50 / p90 | Gate |
|---|---:|---:|---:|---:|---|
| Can WO20 | 108 / 30,905 | 12 / 3,017 | 70.5005% | 22.816 / 461.006 | **Fail** (limit 5%) |
| Square WO50 | 135 / 43,601 | 15 / 4,564 | 61.4154% | 10.169 / 451.928 | **Fail** (limit 5%) |

Training took 780.21 seconds (Can) and 774.59 seconds (Square), respectively.
The graph stages were still run to record the remaining A0 measurements, but
neither task passed the combined A0 gate.

## 3. G3 — graph reachability and shortening

Nodes use the v2.0g V1 chunk-boundary construction, within-demo temporal
edges, v2.0s object-cell bridge rule, kNN 64, dθ≤80, and Λ=10.5. Square uses
the v2.0g settling-aware movement scan and its settled object pose for cell
assignment. Can uses the v2.0f movement scan. Accepted bridge pairs are
eligible cross-demo pairs after the dθ and finite-goal checks. There are no
failed selected demos in either composition, so the failed-node fraction is
not applicable.

| Task | Nodes | Pre-movement bridge nodes | Accepted bridge pairs | Success nodes with finite C | Failure nodes with finite C | Success nodes C<C0 | Shortening p50 / p90 (frames) | C_start / demo length median, worse / okay |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Can WO20 | 6,933 | 2,847 | 3,377 | 100% | N/A (0 failure nodes) | 3.548% | 70.627 / 377.855 | 0.9816 / 0.9784 |
| Square WO50 | 9,811 | 3,357 | 16,531 | 100% | N/A (0 failure nodes) | 7.848% | 70.454 / 298.694 | 0.9770 / 0.9788 |

| Task | Quality | Nodes | C<C0 fraction | Shortening p50 / p90 (frames) | Finite-C fraction |
|---|---|---:|---:|---:|---:|
| Can | Worse | 6,132 | 3.865% | 83.988 / 377.855 | 100% |
| Can | Okay | 801 | 1.124% | 8.783 / 13.016 | 100% |
| Square | Worse | 7,189 | 8.221% | 90.424 / 314.520 | 100% |
| Square | Okay | 2,622 | 6.827% | 34.905 / 92.243 | 100% |

All success-row costs satisfy C≤C0. The bridge construction records and
cost arrays are under each task's `v21/graph/` directory.

## 4. G4 — GSR and graph+AWR weights

Statistics are over DQC actor rows (complete five-action chunks), with no
normalization of either weight set. “Sum / row mean” is split by worker
quality.

| Task | Weight source | Rows | p10 / p50 / p90 | Zero rows / fraction | ESS | Weight sum | Worse sum / mean | Okay sum / mean |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Can | GSR retrieval | 33,802 | 2.636e−12 / 0.2799 / 2.7014 | 310 / 0.9171% | 8,104.88 | 33,003.24 | 26,489.34 / 0.8848 | 6,513.90 / 1.6862 |
| Can | Graph advantage | 33,802 | 1 / 1 / 1 | 5 / 0.0148% | 33,505.10 | 33,319.58 | 29,489.31 / 0.9850 | 3,830.27 / 0.9915 |
| Square | GSR retrieval | 48,015 | 0.000425 / 0.6776 / 2.3758 | 0 / 0% | 17,607.61 | 47,466.06 | 31,166.18 / 0.8842 | 16,299.88 / 1.2767 |
| Square | Graph advantage | 48,015 | 1 / 1 / 1 | 10 / 0.0208% | 47,117.88 | 46,637.34 | 34,120.40 / 0.9680 | 12,516.94 / 0.9804 |

The graph+AWR weights are `exp((C(s)−(5+C(s′)))/5)`, with weight zero
when either endpoint cost is infinite. The GSR weights use β₁/β₂ from Table
IV and K=M=16 as recorded above; no similarity-augmented GSR edges were
added. Per-row weight files and hashes are in `v21/graph/`.

## 5. Actor runs and reference results

| Task | Condition | Training | Evaluation | 50k–300k curve | Last 3 mean | AUC | Success length p50 / mean | Time |
|---|---|---|---|---|---:|---:|---|---|
| Can WO20 | BC | Not run: A0 G2 failed | N=1 not run | — | — | — | — | — |
| Can WO20 | GSR weighted BC | Not run: A0 G2 failed | N=1 not run | — | — | — | — | — |
| Can WO20 | graph+AWR | Not run: A0 G2 failed | N=1 and N=32 not run | — | — | — | — | — |
| Square WO50 | BC | Not run: A0 G2 failed | N=1 not run | — | — | — | — | — |
| Square WO50 | GSR weighted BC | Not run: A0 G2 failed | N=1 not run | — | — | — | — | — |
| Square WO50 | graph+AWR | Not run: A0 G2 failed | N=1 and N=32 not run | — | — | — | — | — |

No last-three differences were calculated because the v2.1 actor runs were
blocked. The following v2.0s full-data DQC results are reference values only;
the BC rows are the same run's N=1 actor evaluation, and graph+AWR was
reported at N=4.

| Task | v2.0s BC N=1 curve (50k–300k); last 3 mean | v2.0s graph+AWR N=4 curve; last 3 mean |
|---|---|---|
| Can MH | 88 / 90 / 72 / 82 / 80 / 84%; 82.0% | 94 / 88 / 88 / 94 / 92 / 86%; 90.7% |
| Square MH | 50 / 58 / 52 / 46 / 56 / 44%; 48.7% | 28 / 52 / 52 / 58 / 52 / 52%; 54.0% |

The image-based GSR paper reports 85±2% for Can WO and 53±1% for Nut
Assembly WO in Table I, averaged over three seeds and the last five
checkpoints, with 50 trials per evaluation. These values are context only,
not a direct comparison to the low-dimensional MH compositions here.
If evaluated with 50 episodes, the binomial standard error at p=0.5 would be
`sqrt(0.25/50)=0.0707`, or **7.1 percentage points**.

## 6. Stage resources, checks, and clean starts

Each listed stage ran alone in its own user systemd scope with a newly
computed `MemoryMax=min(40% × MemAvailable, 12 GiB)`, recursive psutil
watching at 1-second intervals with an abort threshold of 80%, and
`/usr/bin/time -v`. Processes used `.pixi/envs/bench/bin/python` and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. No completed stage triggered the RSS
watchdog. Rows marked superseded are retained as diagnostic attempts.

| Stage | MemoryMax (B) | Wall time | Maximum RSS (KiB) | Exit / note |
|---|---:|---:|---:|---|
| Can subset selection | 4,045,930,496 | 0:02.05 | 112,924 | 0 |
| Can dθ, 20k | 4,040,522,137 | 13:13.22 | 1,572,032 | 0 |
| Can graph, initial exponent-sign check | 4,068,519,116 | 0:35.41 | 1,351,432 | 4; superseded diagnostic |
| Can graph, corrected exponent check | 3,999,824,281 | 0:39.45 | 1,350,860 | 4; G2 gate failed |
| Square subset selection | 4,039,409,664 | 0:02.05 | 112,640 | 0 |
| Square dθ, 20k | 4,028,006,400 | 13:08.04 | 1,598,668 | 0 |
| Square graph, first scan attempt | 4,053,249,228 | 0:12.13 | 1,006,804 | 1; superseded, wrong movement scan |
| Square movement-check command, first attempt | 4,050,798,182 | 0:01.04 | 15,128 | 1; syntax error |
| Square movement-check command, corrected | 4,053,403,238 | 0:02.05 | 177,840 | 0 |
| Square source/subset alignment check | 3,988,524,236 | 0:02.05 | 177,524 | 0 |
| Square graph, v2.0g scan and cell-pose correction | 4,034,016,051 | 0:53.50 | 1,358,400 | 4; G2 gate failed |

The initial Square graph attempt exposed that the graph workflow was using the
v2.0f movement scan rather than the v2.0g settling-aware Square scan. The
workflow was corrected and rerun; the corrected G3/G4 values above are
canonical. Can's initial graph result had a sign error in its continuation
exponent diagnostic; the corrected result is canonical. The failed diagnostic
outputs are retained in `can_mh/v21/intermediate/graph_sign_bug/` and the
stage logs.

The initial A0 stages and both corrected graph stages began with all four
worktrees clean. Root implementation commits for this task are `92325c6`
(`Implement v2.1 GSR composition workflow`), `c96cfec` (`Complete v2.1 A0
audits before training gate`), `4102f35` (`Fix v2.1 continuation exponent
gate`), and `8cd8889` (`Match v2.1 Square settling graph nodes`). DQC adds
`eab8dac` (`Support v2.1 GSR artifacts and episode means`). QC and FQL source
did not change. The root records the DQC submodule pointer update.

`py_compile` for the v2.1 workflow and `bash -n` for the stage runners passed;
`git diff --check` passed before commits. Pytest was not run.

## 7. Artifacts

- Command documentation: [`RUN_v2.1.md`](RUN_v2.1.md)
- Workflow: [`v21_gsr_composition.py`](../experiments/v21_gsr_composition.py)
- Stage drivers: [`v21_run.sh`](../experiments/v21_run.sh),
  [`v21_run_stage.sh`](../experiments/v21_run_stage.sh)
- Can selection, dθ, graph and weights: `outputs/robomimic/can_mh/v21/`
- Square selection, dθ, graph and weights: `outputs/robomimic/square_mh/v21/`
- Memory caps, clean-start records, watchdog records, and `/usr/bin/time -v`
  logs: `outputs/robomimic/{can,square}_mh/v21/logs/`
- The actor run directories do not exist because A0 G2 failed for both tasks.

## push 명령

Push was not performed. Pending commits are listed newest first. FQL is
detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to
`origin/master`.

### QC (`graph-critic`)

- `a687a0e Preserve critic pytree during BC-only updates`
- `02faa7f Add BC-only training and robomimic ablation support`
- `f76020c Load reconstructed v2.0m observations by memmap`
- `d8b9649 Canonicalize v2.0m relative quaternion inputs`
- `a95c4c0 Use composite arm controller for v2.0m`
- `d82355c Add v2.0m absolute actions and observation history`
- `bdb8cc7 Add graph contrast pair critic training`
- `2344dc3 Add graph-advantage BC weights for v2.0g`
- `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`

### FQL (`master`)

변경 없음.

### DQC (`graph-critic`)

- `eab8dac Support v2.1 GSR artifacts and episode means`
- `290725c Add Can MG DQC workflow and actor baseline`
- `9fa1bb7 Use absorbing-goal protocol for robomimic DQC`
- `8aa386d Add robomimic v2.0o DQC support`

### Root (`quasi_develop`)

- `2540eff Refresh v2.1 pending root commits`
- `4f2905d Fix v2.1 report paths and source locations`
- `e533ff8 List v2.1 report in push commands`
- `11d0c8b Report v2.1 GSR composition gates`
- `8cd8889 Match v2.1 Square settling graph nodes`
- `4102f35 Fix v2.1 continuation exponent gate`
- `c96cfec Complete v2.1 A0 audits before training gate`
- `92325c6 Implement v2.1 GSR composition workflow`
- `39674c5 Report v2.0y Can MG resimulation results`
- `fe25aab Avoid XML serialization in v2.0y state capture`
- `53d60ec Fix v2.0y robomimic state capture`
- `26e1c76 Add v2.0y Can MG resimulation workflow`
- `71ef505 List v2.0x pending push commits`
- `b5ad68f Report v2.0x Can MG deterministic BC gate`
- `b403630 Prepare v2.0x robomimic BC gate`
- `0ed1d94 Report v2.0w Can MG ablations`
- `f9a936d Validate Can MG targets on critic-valid rows`
- `08552e3 Implement v2.0w Can MG graph and BC ablations`
- `e751e78 Report v2.0v counterfactual candidate outcomes`
- `55cd558 Fix v2.0v offline candidate indexing`
- `1f72321 Add v2.0v counterfactual candidate analysis`
- `237df3d List v2.0u pending push commits`
- `22fe0a1 Report v2.0u oracle rollback results`
- `d2768dc Run v2.0u candidate branches in place`
- `c25dee3 Restore robosuite controller history for v2.0u`
- `8edf382 Add v2.0u full-state oracle rollback`
- `bc48bc3 Report v2.0t oracle lookahead results`
- `15721a9 Add v2.0t determinism percentiles`
- `6c825c7 Fix v2.0t DQC import path`
- `66628fc Add v2.0t oracle lookahead evaluation`
- `62f0acb Report v2.0s absorbing-goal retraining results`
- `d05fdec Report all v2.0s posttrain sampler targets`
- `18fdbb3 Fix v2.0s TD action critic diagnostic input`
- `d95ea9a Record QC robomimic success tail protocol`
- `2185264 Use task movement scans for v2.0s graphs`
- `d689d25 Use demo-local states in v2.0s reset gate`
- `42db5f2 Initialize robomimic observations for v2.0s gate`
- `7fb3b4b Make v2.0s stage runner executable`
- `0859265 Implement v2.0s absorbing-goal DQC workflow`
- `2ce2840 Report v2.0r DQC TD diagnosis`
- `8310763 JIT v2.0r evaluator candidate reconstruction`
- `3f3a975 Fix v2.0r vmapped critic logit indexing`
- `370e9f9 Fix v2.0r vmapped candidate distance check`
- `02b15d6 Match v2.0r evaluator candidate scoring shape`
- `6103db0 Expand v2.0r reward and terminal protocol audit`
- `c0cf46a Preserve per-row value outputs in v2.0r`
- `b882339 Match v2.0r graph target verification order`
- `4b2df53 Measure v2.0r evaluator candidate agreement`
- `ffab2f8 Fix v2.0r diagnostic evaluator reference`
- `1bccdc3 Align v2.0r row groups with requested ranges`
- `c5305eb Handle empty v2.0r diagnostic groups`
- `e1b01c7 Fix v2.0r critic batch summaries`
- `d5e908d Add v2.0r DQC TD diagnostics`
- `f4a475a Update v2.0q pending push list`
- `d661306 Fix v2.0q report spacing`
- `f9dbc1d Report v2.0q Square critic diagnostics`
- `f8ce6e2 Use split graph costs for v2.0q comparisons`
- `208b70a Use trained graph costs in v2.0q D1`
- `d51ddf8 Separate success labels in v2.0q horizon check`
- `7beac96 Restrict v2.0q graph exponent check to loss rows`
- `46de604 Add v2.0q DQC critic diagnostics`
- The final push-list update is current root `HEAD`; the root command below
  prints its hash and title.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
