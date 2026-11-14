Dataset: OGBench cube-double-play 표준 데이터(100만), singletask task 1(학습), task 1·4(진단).

# Graph Critic v1.8c — cube target saturation check

Date: 2026-11-14  
Branch: `quasi_develop`; QC fork branch: `graph-critic`

## Commits, clean state, and checks

| Item | Result |
|---|---|
| Execution commit, root | `29c494638a7b5c1b250d9b9c1a9fa9b7d843bc2d` |
| Execution commit, QC | `f12e624ff62a23c77366e751832361fe8a017f79` |
| Execution commit, FQL | `e8cd16eb490332924dfa2492097219f181765933` (detached; equals `origin/master`) |
| Execution commit, DQC | `341c52956ac445238cf95d71817451c4531efd7e` |
| `git_dirty` before D1/D2/target/QC | `false` in root, QC, FQL, and DQC |
| Automated tests | Not run |
| Static checks | `py_compile experiments/v18c_diagnostics.py` and `git diff --check`: passed |

| Stage | Elapsed time |
|---|---:|
| D1, 100 task resets and graph-node matching | 8.6 s |
| D2, task 1 checkpoint restore and 50 episodes | ≈34 s |
| D2, task 4 checkpoint restore and 50 episodes | ≈64 s |
| Task 1 γ=0.999 target-only build and validation | ≈2.8 s |
| QC graph, task 1, 300k updates and twelve 50-episode evaluations | 25 min 42 s |

The first D1 attempt used an unregistered dataset-style environment ID and
stopped at initialization; no environment step or output was produced. The
corrected script uses the singletask environment ID. A subsequent D1 attempt
was stopped because it computed cube-symmetry rotations for every graph node;
the final run first filters nodes by position and contact, then checks rotation.
The target-only builder found a maximum `7.6294e-6` difference when recreating
the saved γ=0.99 target from graph `float32` costs. Its audit therefore allows
`1e-5` absolute y tolerance while requiring validity, source labels, and loss
mask to match exactly. No graph was rebuilt or changed.

## D1 — evaluation-start costs

For each task, 50 reset seeds (0–49) were matched to graph nodes using the
v18b object tolerances (`δxy=4 cm`, `δz=1 cm`, cube-symmetry `δrot=15°`, and
matching `obs[18] > 0.5`). The start robot observation was repeated five times.
Among object-matching nodes, the nearest flattened normalized 5×19 robot
window by Euclidean distance was selected. C quantiles use only matched starts
whose selected graph node had finite cost.

| Task | `B*` | Object match | Unmatched | Unreachable / all starts | Unreachable / matched | Reachable C count | C p10 / p50 / p90 (steps) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 35/50 (0.70) | 15/50 | 4/50 (0.08) | 4/35 (0.1143) | 31 | 521.37 / 801.27 / 1,345.17 |
| 4 | 5 | 43/50 (0.86) | 7/50 | 0/50 (0.00) | 0/43 (0.0000) | 43 | 388.77 / 726.34 / 954.45 |

## D2 — QC TD successful episode lengths and rewards

The v18b task 1 and task 4 `params_300000.pkl` checkpoints were restored. Each
was evaluated on 50 reset seeds (0–49), with no learning. Successful-step
quantiles include only episodes whose environment reward first reached zero;
the environment step count is the frame step, not the number of five-action
chunks.

| Task | Successful episodes | Success rate in this seeded re-evaluation | Success-step p10 / p50 / p90 |
|---:|---:|---:|---:|
| 1 | 37/50 | 0.74 | 58.6 / 64 / 210.6 |
| 4 | 9/50 | 0.18 | 143.8 / 376 / 483.2 |

Both source QC runs recorded `sparse=false`. Dataset relabel rewards therefore
remain dense: `number of cubes within 4 cm of their goals − 2`. The environment
uses the same partial reward values `−2`, `−1`, and `0`; zero means both cubes
meet the goal condition.

| Task | D1 reachable-start C p50 | D2 success-step p50 | C p50 / success-step p50 |
|---:|---:|---:|---:|
| 1 | 801.27 | 64 | 12.52× |
| 4 | 726.34 | 376 | 1.93× |

## Task 1 targets: γ=0.99 versus γ=0.999

Both targets use the unchanged v18b graph, discounted target kind, `h=5`, and
the same dataset ID. Statistics are over loss-masked rows. The capped fraction
is `source == 2` among those rows.

| γ | Graph hash matches v18b | Valid / loss mask | Capped fraction | y mean / p50 / p90 / max | `(1−γ)y` p10 / p50 / p90 |
|---:|---|---:|---:|---:|---:|
| 0.99, v18b | Yes | 0.996 / 0.996 | 0.203639 | 99.5014 / 99.9878 / 100 / 100 | 0.9946 / 0.9999 / 1.0000 |
| 0.999, v18c | Yes | 0.996 / 0.996 | 0.203639 | 639.1443 / 592.3530 / 1,000 / 1,000 | 0.4057 / 0.5924 / 1.0000 |

| Artifact | Value |
|---|---|
| Graph hash | `733e17c18d34aa724e74f380e361b535531a56f84ca474187d8ec0abf063a574` |
| New target content hash | `a8d84e31343eae21cc37af41ae2674b46df10e7adf25b9af9c6d93a416077dfb` |
| Dataset ID | `ogbench:cube-double-play-singletask-task1-v0:a73d1a33d029cedb8bc170ef94791ec585fa2d9450096f4f2a02b8cfbcf608c9` |

## Task 1 QC graph-critic performance

Success values are the environment's 50-episode success metric at 25k-step
intervals. AUC is trapezoidal area over 25k–300k, divided by the interval
length. Threshold steps use strict `success > threshold` comparisons.

| Method | Success 25k / 50k / 75k / 100k / 125k / 150k / 175k / 200k / 225k / 250k / 275k / 300k | Last 4 mean (225k–300k) | First >0.5 | First >0.9 | AUC | Training time |
|---|---|---:|---:|---:|---:|---:|
| QC TD, v18b, γ=.99 | 0.08 / 0.24 / 0.32 / 0.58 / 0.64 / 0.72 / 0.72 / 0.82 / 0.80 / 0.64 / 0.80 / 0.78 | 0.755 | 100k | Not reached | 0.6100 | Existing run |
| QC graph, v18b, γ=.99 | 0.02 / 0.00 / 0.02 / 0.04 / 0.06 / 0.14 / 0.00 / 0.10 / 0.12 / 0.14 / 0.12 / 0.20 | 0.145 | Not reached | Not reached | 0.0773 | Existing run |
| QC graph, v18c, γ=.999 | 0.00 / 0.00 / 0.02 / 0.04 / 0.02 / 0.00 / 0.04 / 0.16 / 0.06 / 0.02 / 0.06 / 0.04 | 0.045 | Not reached | Not reached | 0.0400 | 25 min 42 s |

## Artifact paths

- Diagnostics and target builder: [v18c_diagnostics.py](../experiments/v18c_diagnostics.py)
- Run commands: [RUN_v1.8c.md](RUN_v1.8c.md)
- D1 starts: `outputs/cube-double-play/v18/v18c/start_costs_task1_task4.json`
- D2 task 1: `outputs/cube-double-play/v18/v18c/qc_td_task1_success_steps.json`
- D2 task 4: `outputs/cube-double-play/v18/v18c/qc_td_task4_success_steps.json`
- γ=0.999 targets: `outputs/cube-double-play/v18/v18c/targets_task1_g0999/`
- QC run directory: `outputs/cube-double-play/v18/v18c/qc_graph_task1_g0999/qc/v18c-cube-t1-qc-graph-g0999/cube-double-play-singletask-task1-v0/sd00020261114_225449/`
- Reused graph and dθ checkpoint: `outputs/cube-double-play/v18/v18b/graphs/task1/` and `outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000/`

## Push 명령

- QC (`graph-critic`): 변경 없음.
- FQL (`master`): 변경 없음.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits:
  - `7a303ec Add v1.8c cube target diagnostics`
  - `c045670 Fix v1.8c task environment lookup`
  - `48488ca Optimize v1.8c start matching`
  - `29c4946 Allow float32 cost precision in v1.8c target audit`
  - This report commit is also pending; its hash/title appears in the command output below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
