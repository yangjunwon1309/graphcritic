Dataset: robomimic v0.1 MH low_dim, Can·Square (각 300 시연).

# Graph Critic v2.0h — best-of-N candidate-count sweep

Date: 2026-11-17  
Branch: `quasi_develop`; QC fork branch: `graph-critic`

## Decision summary

N=1 (the unranked BC proposal) had the highest checkpoint-averaged success
for both Square runs. For Can, N=4 was highest for QC TD and graph, at 0.820
for each run, compared with N=1 at 0.770 and 0.780. Across the same reset
seeds and checkpoints, Can N=4 beat and lost to N=1 in 17/12 TD episodes and
16/12 graph episodes. This is a modest single-seed gain; the result does not
show a general benefit from larger candidate sets. N=8 and N=32 were below
N=1 on all four task/run combinations by checkpoint-averaged success.

Candidate sets were nested: every decision generated one deterministic batch
of 32 flow-noise proposals, and N used its first N proposals. Evaluations
used reset seeds 0–49 at each checkpoint. No model was trained or modified.

## Commits, clean state, and checks

| Item | Result |
|---|---|
| Root evaluator / runbook commit | `9a800db` — `Add v2.0h nested candidate-count evaluation` |
| Root candidate-prefix optimization | `b3c02eb` — `Score only requested v2.0h candidate prefixes` |
| Root at canonical evaluation starts | Clean, `quasi_develop`, `b3c02eb` |
| QC at canonical evaluation starts | Clean, `graph-critic`, `2344dc3` |
| FQL | Clean, detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master` |
| DQC | Clean, `graph-critic` at `341c52956ac445238cf95d71817451c4531efd7e` |
| Submodule changes | None for this sweep |
| Static checks | `py_compile experiments/v20h_nsweep_eval.py` and `git diff --check` passed |
| Tests / training | No tests requested or run; no training |

All four worktrees were checked clean before every process. The discarded
Square TD 200k attempt started from root `9a800db`; canonical checkpoint
processes started from root `b3c02eb`. QC/FQL/DQC revisions were unchanged
throughout. The initial Square TD 200k run was stopped after 12 N=1 episodes
because it computed all 32 flow actions for every requested N. It produced no
canonical JSON. The evaluator was optimized to score only each requested
prefix; the successful canonical run used commit `b3c02eb`. The partial attempt is retained under
`outputs/robomimic/square_mh/v20h_nsweep/intermediate/`.

The existing checkpoints and their original run directories were read-only
inputs. New outputs are under
`outputs/robomimic/{square,can}_mh/v20h_nsweep/`.

## Evaluation and score definitions

Each checkpoint was evaluated in its own process on 50 episodes with reset
seeds 0–49. N values were evaluated in ascending order, each from the same
reset seed. Since selected actions can differ, later states within an episode
can differ across N; proposal noise is nested at matching episode and
decision indices.

N=1 is the actor's unranked BC proposal. The saved TD rule selected
`argmax(mean(Q heads))`. Graph selected
`argmax(−max(softplus(Q heads)))`, matching its conservative ensemble rule.
For every action decision, the evaluator recorded the max-minus-min range of
the exact selection scores across that N's candidates and the absolute raw
head difference `|Q1−Q2|` for the selected proposal. Episode-level and pooled
decision-level mean and p50 values are included below. Successful episode
length p50 is computed only from successful episodes.

## Success and successful episode length

Each cell is `success rate / successful-episode length p50` in environment
steps. Length p50 is undefined if a checkpoint has no successes; every
checkpoint/N combination here had at least one success.

### Square

| Run | Checkpoint | N=1 | N=4 | N=8 | N=32 |
|---|---:|---:|---:|---:|---:|
| QC TD | 200k | 0.48 / 230.5 | 0.24 / 148.5 | 0.08 / 123.5 | 0.02 / 131.0 |
| QC TD | 250k | 0.48 / 235.5 | 0.20 / 142.5 | 0.20 / 149.0 | 0.12 / 128.0 |
| QC TD | 300k | 0.44 / 197.5 | 0.36 / 159.0 | 0.22 / 117.0 | 0.10 / 183.0 |
| QC graph V1 | 200k | 0.48 / 231.0 | 0.38 / 163.0 | 0.42 / 198.0 | 0.22 / 182.0 |
| QC graph V1 | 250k | 0.62 / 251.0 | 0.54 / 168.0 | 0.46 / 149.0 | 0.24 / 150.5 |
| QC graph V1 | 300k | 0.44 / 188.0 | 0.32 / 162.0 | 0.34 / 199.0 | 0.38 / 159.0 |

### Can

| Run | Checkpoint | N=1 | N=4 | N=8 | N=32 |
|---|---:|---:|---:|---:|---:|
| QC TD | 150k | 0.80 / 179.5 | 0.72 / 118.5 | 0.60 / 107.5 | 0.24 / 87.5 |
| QC TD | 300k | 0.74 / 160.0 | 0.92 / 127.0 | 0.82 / 117.0 | 0.80 / 107.0 |
| QC graph V1 | 150k | 0.84 / 179.5 | 0.80 / 126.0 | 0.70 / 119.0 | 0.74 / 111.0 |
| QC graph V1 | 300k | 0.72 / 162.5 | 0.84 / 139.0 | 0.80 / 129.0 | 0.80 / 114.5 |

## Checkpoint-averaged best N and paired episodes

Success rates below average checkpoint rates with equal weight per
checkpoint. Paired outcomes sum episodes across checkpoints, comparing each
N with N=1 at the same reset seed. “N wins” means N succeeded and N=1 failed;
“N loses” means N=1 succeeded and N failed. Thus Square totals cover 150
paired episodes per N, and Can totals cover 100.

| Task / run | Best N | Best mean success | N best − N=1 | N=4 wins / loses | N=8 wins / loses | N=32 wins / loses |
|---|---:|---:|---:|---:|---:|---:|
| Square QC TD | 1 | 0.467 | 0.000 | 21 / 51 | 15 / 60 | 9 / 67 |
| Square QC graph V1 | 1 | 0.513 | 0.000 | 27 / 42 | 31 / 47 | 20 / 55 |
| Can QC TD | 4 | 0.820 | +0.050 | 17 / 12 | 19 / 25 | 9 / 34 |
| Can QC graph V1 | 4 | 0.820 | +0.040 | 16 / 12 | 12 / 15 | 16 / 17 |

Can's N=4 mean improvement corresponds to small net paired advantages
(17−12 and 16−12). Square had fewer N successes than N=1 at every N when
averaged over checkpoints. Larger N did not consistently improve outcomes.

## Q̂ range and critic-head disagreement

Each entry is `mean / p50`. “Decision” pools per-action-decision values
within each checkpoint, then averages the checkpoint summaries with equal
weight. “Episode” first summarizes decision values within each episode, then
reports the mean and p50 across episodes; the table again averages checkpoint
summaries equally. N=1 has zero score range by definition. Q̂ range is in the
critic's selection-score units; raw units differ between TD and graph.

| Task | Run | N | Q̂ range: decision mean / p50 | Q̂ range: episode mean / p50 | `|Q1−Q2|`: decision mean / p50 | `|Q1−Q2|`: episode mean / p50 |
|---|---|---:|---:|---:|---:|---:|
| Square | TD | 1 | 0.000 / 0.000 | 0.000 / 0.000 | 1.081 / 0.514 | 0.974 / 0.633 |
| Square | TD | 4 | 2.432 / 1.821 | 2.382 / 2.304 | 1.632 / 0.748 | 1.495 / 1.025 |
| Square | TD | 8 | 3.581 / 2.836 | 3.514 / 3.438 | 2.009 / 0.843 | 1.871 / 1.217 |
| Square | TD | 32 | 5.737 / 4.894 | 5.677 / 5.544 | 2.408 / 0.983 | 2.336 / 1.520 |
| Square | Graph V1 | 1 | 0.000 / 0.000 | 0.000 / 0.000 | 6.617 / 4.288 | 6.153 / 5.373 |
| Square | Graph V1 | 4 | 12.858 / 9.327 | 12.760 / 11.845 | 5.538 / 3.261 | 5.008 / 4.220 |
| Square | Graph V1 | 8 | 18.448 / 14.945 | 18.175 / 17.228 | 5.447 / 3.082 | 4.932 / 4.160 |
| Square | Graph V1 | 32 | 27.907 / 23.796 | 27.963 / 26.205 | 4.937 / 2.716 | 4.569 / 4.074 |
| Can | TD | 1 | 0.000 / 0.000 | 0.000 / 0.000 | 1.250 / 0.652 | 1.074 / 0.787 |
| Can | TD | 4 | 2.668 / 1.820 | 2.364 / 2.070 | 1.524 / 0.594 | 1.144 / 0.694 |
| Can | TD | 8 | 3.940 / 2.918 | 3.409 / 2.898 | 1.913 / 0.699 | 1.396 / 0.734 |
| Can | TD | 32 | 6.221 / 5.035 | 5.631 / 5.379 | 2.386 / 0.989 | 1.863 / 1.218 |
| Can | Graph V1 | 1 | 0.000 / 0.000 | 0.000 / 0.000 | 5.673 / 2.815 | 5.108 / 3.901 |
| Can | Graph V1 | 4 | 10.173 / 6.162 | 9.551 / 8.588 | 4.616 / 1.772 | 3.575 / 2.011 |
| Can | Graph V1 | 8 | 14.333 / 9.427 | 13.375 / 12.138 | 4.230 / 1.680 | 3.222 / 1.925 |
| Can | Graph V1 | 32 | 22.834 / 17.041 | 20.671 / 18.260 | 3.950 / 1.521 | 2.849 / 1.580 |

As expected, the candidate-score range rises with N. For graph, the selected
candidate's two-head disagreement decreases as N grows in both tasks. The TD
disagreement increases with N on average. These diagnostics describe critic
scores and do not by themselves show that higher-ranked candidates are better.

## Memory policy and stage timing

Every canonical checkpoint ran as a separate sequential process in its own
user systemd scope. Before each stage, the cap was recalculated as
`min(40% × MemAvailable, 12 GiB)`. A one-second psutil process-tree watcher
aborted above 80% of the cap and wrote a JSON record; `/usr/bin/time -v`
measured each process. `XLA_PYTHON_CLIENT_PREALLOCATE=false` was set. No
canonical stage triggered the watcher. Canonical caps ranged from
4,728,368,332 to 4,814,831,616 bytes.

| Task / run / checkpoint | MemoryMax (bytes) | Wall time | Maximum RSS (KiB) | Exit |
|---|---:|---:|---:|---:|
| Square TD 200k | 4,814,831,616 | 30:55.55 | 2,512,972 | 0 |
| Square TD 250k | 4,800,779,059 | 30:20.64 | 2,514,572 | 0 |
| Square TD 300k | 4,789,516,697 | 29:47.01 | 2,516,296 | 0 |
| Square graph 200k | 4,760,870,912 | 28:31.97 | 2,524,460 | 0 |
| Square graph 250k | 4,751,892,480 | 27:25.42 | 2,526,516 | 0 |
| Square graph 300k | 4,737,268,121 | 28:27.90 | 2,521,788 | 0 |
| Can TD 150k | 4,754,780,979 | 17:40.07 | 2,496,024 | 0 |
| Can TD 300k | 4,746,385,817 | 14:19.95 | 2,500,500 | 0 |
| Can graph 150k | 4,733,414,604 | 15:17.43 | 2,510,288 | 0 |
| Can graph 300k | 4,728,368,332 | 15:13.32 | 2,509,448 | 0 |

The discarded first Square TD 200k attempt ran for 2:07.80 under a
4,820,128,563-byte cap, reached 2,364,940 KiB RSS, and exited 241 after it was
stopped at 12 N=1 episodes. It is not included in the results above. No output
checkpoint or source run was changed.

## Artifacts

- Evaluator: `experiments/v20h_nsweep_eval.py`
- Run commands: [RUN_v2.0h.md](RUN_v2.0h.md)
- Square evaluation JSON/logs: `outputs/robomimic/square_mh/v20h_nsweep/eval/` and `logs/`
- Can evaluation JSON/logs: `outputs/robomimic/can_mh/v20h_nsweep/eval/` and `logs/`
- Discarded partial attempt: `outputs/robomimic/square_mh/v20h_nsweep/intermediate/partial_unoptimized_td_step_200000.log`

## push 명령

- QC (`graph-critic`): `2344dc3 Add graph-advantage BC weights for v2.0g`; `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits:
  - `b3c02eb` Score only requested v2.0h candidate prefixes
  - `9a800db` Add v2.0h nested candidate-count evaluation
  - `3204b4e` List v2.0g pending push commits
  - `fbaec2d` Record v2.0g graph advantage and Square results
  - `c170078` Implement v2.0g weighted BC and Square settling
  - `30f3957` Record v2.0f corrected robomimic pose results
  - `87ca7be` Collect v2.0f final success lengths
  - `08cace2` Align v2.0f targets with QC chunk validity
  - `6911a11` Handle empty v2.0f G1 source sets
  - `065382d` Mask held-out v2.0f graph targets correctly
  - `49daf80` Read v2.0f pose from wrapped robosuite simulator
  - `0a6ca3c` Initialize robomimic observations in v2.0f pose audit
  - `0c4a4f8` Implement v2.0f corrected robomimic pose workflow
  - `c93337b` Record v2.0e reset and movement gate results
  - `e9172dc` Fix v2.0e QC import path
  - `8c0f6cd` Add v2.0e robomimic reset movement diagnostics
  - `a7d911f` Record v2.0d robomimic switch gate results
  - `62dccf5` Use direct potential for v2.0d pre-move G1 states
  - `7966b15` Build v2.0d switch graph and G1 diagnostics
  - `54f7564` Scan v2.0d first movement after frame three
  - `f96c1c1` Add v2.0d pre-movement S1 gate
  - `5949daa` Add v2.0d robomimic contract inspection
  - `7c14603` Record v2.0c Can S1 stop results
  - `573611e` Audit v2.0c relative position conventions
  - `26f3fd6` Correct robomimic events for v2.0c
  - `636b31a` List v2.0b pending push commits
  - `107a23c` Record v2.0b robomimic S1 gate results
  - `041dc2d` Count v2.0b grasp predicates separately from primitives
  - `900c7a9` Revise robomimic grasp events for v2.0b
  - `7776f90` Record v2.0 S1 stop results
  - `15add55` Copy v2.0 initial pose samples before state replay
  - `71b7bd9` Replay v2.0 pose samples in demo-specific models
  - `2a1007d` Guard robomimic simulator cleanup in S1
  - `c00535f` Load v2.0 adapter outside QC env package shadowing
  - `4f7e1dc` Implement v2.0 robomimic MH graph workflow
  - `eb57bfa` Record v1.9g graph monotonicity results
  - `1ab2395` Match v1.9g trajectory sampling to v1.9f
  - `a7a1975` Implement v1.9g simplified cube graphs
  - `4e998a4` Record v1.9f QC graph diagnostics
  - `7ddcadb` Restrict v1.9f T ranking states to successes
  - `486b148` Serialize unmatched v1.9f costs as null
  - `ba07e1e` Record cube task success in v1.9f rollouts
  - `4088258` Write v1.9f evaluation summary to file
  - `fab3db3` Fix v1.9f evaluation artifact paths
  - `4cbd490` Add v1.9f checkpoint diagnostics
  - `96db121` Record v1.9e robot-conditioned graph results
  - `18c21ef` Implement v1.9e robot-conditioned layout potentials
  - The v2.0h report commit is current `HEAD`; its exact hash and title are printed by the root command below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
