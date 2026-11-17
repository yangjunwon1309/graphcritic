Dataset: robomimic v0.1 MH low_dim, Can·Square (각 300 시연).

# Graph Critic v2.0i — stitching locations and policy failure analysis

Date: 2026-11-17
Branch: `quasi_develop`; QC fork branch: `graph-critic`

## Scope and measurement rules

This is a data and checkpoint evaluation. No graph or target was built or
changed, and no training was run. World object pose uses the corrected v2.0f
slice `obs[16:23]`; hand-relative pose uses `obs[9:16]`. Frame 0 is excluded;
Square analysis starts after settling frame 5. Target centers are the medians
of first-success world object positions: Can
`(0.17021, 0.35213, 0.91637) m`, Square
`(0.22999, 0.10018, 0.88783) m`.

The request did not specify a numeric gripper-closed cutoff. A data check found
the open plateau near 0.079–0.080 m and post-close, held-object minima around
0.030–0.050 m. At `q0−q1 ≤ 0.06 m`, all skill groups in both tasks had a lift
detected in the first 30 frames after closing. This cutoff is used throughout
D-a, D-b, and D-e. The initial `0.02 m` pass is retained under
`intermediate/gripper_threshold_002/`; its phase and recovery summaries are
superseded below. D-b uses the specified 1 cm lift, 5 mm drop, 1 cm/10° slip,
2 cm re-open/re-close, and 2 cm insertion re-increase thresholds. D-d uses
`τ ≤ 80` and `Λ=10.5` frames.

## Commits, clean state, and checks

| Stage | Root execution commit | QC execution commit | Start state |
|---|---|---|---|
| First D-a–D-d pass, D-e, and C | `a110610d3bdeab49f6b708916cb3c1b025261f4b` | `2344dc3b8d4bc9234137038c9f4eaf6f1ef08828` | Root, QC, FQL, DQC all clean |
| Calibrated closed threshold; regenerated D-a–D-d and reclassified D-e | `f23e5e3e790177f1569232e5151ff2dfed0f0a7d` | unchanged | All four clean |
| Pooled decision diagnostics for D-e | `fc27f8bf99aa41212b9b623f5db6252ec268fe95` | unchanged | All four clean |

FQL was clean and detached at `e8cd16eb490332924dfa2492097219f181765933`,
equal to `origin/master`. DQC was clean at
`341c52956ac445238cf95d71817451c4531efd7e`. Only the root changed; no
submodule source or pointer changed. Root `py_compile` and `git diff --check`
passed. Pytest was not run. The first pooled-diagnostic postprocessor attempt
exited before writing output because it indexed critic-head axes incorrectly;
the indexing was fixed and the retry completed. The unsuccessful log is
retained.

## Memory policy and stage timing

Every experiment stage ran as its own process in a user systemd scope. The
cap was recalculated immediately before launch as
`min(40% × MemAvailable, 12 GiB)`; the 1-second recursive psutil watcher
terminated above 80% and wrote an abort JSON. Stages used `/usr/bin/time -v`
and `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Available memory was about 11 GiB;
caps were 4.39–4.43 GiB. No successful stage triggered the RSS watcher.

| Stage / attempt | MemoryMax | Wall time | Maximum RSS | Exit |
|---|---:|---:|---:|---:|
| Initial Square D-a–D-d, closed cutoff 0.02 (superseded) | 4,748,582,912 B | 4.06 s | 224,848 KiB | 0 |
| Initial Can D-a–D-d, closed cutoff 0.02 (superseded) | 4,745,714,073 B | 3.05 s | 204,992 KiB | 0 |
| D-e graph V1, 250k; N=1 and 32, rollout recording | 4,724,503,347 B | 14:28.01 | 2,420,188 KiB | 0 |
| D-e TD, 250k; N=32, rollout recording | 4,743,299,072 B | 8:12.82 | 2,371,656 KiB | 0 |
| C TD min aggregation, 200k; N=4 and 32 | 4,737,690,828 B | 15:41.28 | 2,427,120 KiB | 0 |
| C TD min aggregation, 250k; N=4 and 32 | 4,751,435,366 B | 15:03.19 | 2,420,364 KiB | 0 |
| C TD min aggregation, 300k; N=4 and 32 | 4,735,039,897 B | 16:07.62 | 2,416,888 KiB | 0 |
| Gripper-range audit | 4,730,372,096 B | 4.06 s | 244,592 KiB | 0 |
| Square closed-cutoff spot check | 4,721,010,278 B | 1.04 s | 42,716 KiB | 0 |
| Final Square D-a–D-d, closed cutoff 0.06 | 4,730,932,428 B | 25.17 s | 225,440 KiB | 0 |
| Final Can D-a–D-d, closed cutoff 0.06 | 4,722,235,801 B | 54.31 s | 206,816 KiB | 0 |
| D-e postprocess, first pooled-head attempt | 4,712,520,089 B | 1.04 s | 73,872 KiB | 1; no output written |
| D-e postprocess, corrected | 4,713,796,403 B | 1.04 s | 78,220 KiB | 0 |

## D-a — phase lengths and duration variance

Approach ends at the first closing onset; grasp ends at the first closed lift;
transport ends just before the first target distance below 5 cm; insertion
ends at first success. Cells show p10 / p50 / p90 frames. Missing-boundary
counts are shown as `lift / within 5 cm`.

### Square

| Skill | Approach | Grasp | Transport | Insertion | Missing boundaries |
|---|---|---|---|---|---:|
| Better | 43.9 / 58.5 / 84.1 | 11 / 18 / 44 | 24.9 / 32.5 / 66.5 | 32 / 42 / 71.2 | 0 / 0 |
| Okay | 48 / 65 / 98.2 | 18 / 40.5 / 86.2 | 31 / 44 / 86.1 | 45.7 / 72.5 / 113.2 | 0 / 0 |
| Worse | 49 / 91 / 165.4 | 22.8 / 39 / 98.1 | 35.9 / 58 / 136.5 | 45.6 / 82.5 / 205 | 0 / 0 |

All 300 Square demos had all phase boundaries. Covariance decomposition
`Cov(phase length, total length) / Var(total length)` gives each phase's share
of total duration variance:

| Skill | Approach | Grasp | Transport | Insertion |
|---|---:|---:|---:|---:|
| Better | 30.5% | 15.4% | 31.3% | 22.8% |
| Okay | 8.3% | 24.8% | 41.4% | 25.5% |
| Worse | 15.3% | 17.8% | 22.3% | 44.7% |
| All | 17.4% | 18.9% | 24.6% | 39.1% |

Worse minus better median phase length was approach `+32.5`, grasp `+21`,
transport `+25.5`, insertion `+40.5` frames.

### Can

| Skill | Approach | Grasp | Transport | Insertion | Missing boundaries |
|---|---|---|---|---|---:|
| Better | 46 / 64.5 / 95 | 7 / 10 / 14 | 37 / 47.5 / 62 | 4 / 9.5 / 13 | 0 / 12 |
| Okay | 53.8 / 81.5 / 131.3 | 9 / 14 / 20.2 | 41.8 / 55 / 67 | 6 / 12 / 18 | 0 / 11 |
| Worse | 61 / 115 / 166.4 | 10 / 23 / 134.2 | 54.3 / 69 / 182.5 | 9.3 / 23 / 39.4 | 0 / 6 |

271 Can demos had all four phase lengths; the other 29 lacked a within-5-cm
boundary. Variance shares:

| Skill | Approach | Grasp | Transport | Insertion |
|---|---:|---:|---:|---:|
| Better | 53.7% | 12.1% | 27.2% | 7.0% |
| Okay | 60.4% | 6.3% | 8.6% | 24.7% |
| Worse | 10.6% | 17.8% | 60.0% | 11.6% |
| All complete demos | 19.8% | 19.3% | 48.5% | 12.4% |

Worse minus better median phase length was approach `+50.5`, grasp `+13`,
transport `+21.5`, insertion `+13.5` frames.

## D-b — recovery events

Counts below are event occurrences, split by phase and skill. Empty phase/type
combinations had zero events. Regrasp/slip/drop/insertion-retry occurrences:

| Task | Event | Phase | Better | Okay | Worse | Total |
|---|---|---|---:|---:|---:|---:|
| Square | Regrasp | Transport | 1 | 6 | 13 | 20 |
| Square | Regrasp | Insertion | 1 | 20 | 24 | 45 |
| Square | Slip | Transport | 18 | 17 | 52 | 87 |
| Square | Slip | Insertion | 69 | 47 | 61 | 177 |
| Square | Drop | Transport | 1 | 5 | 13 | 19 |
| Square | Insertion retry | Insertion | 9 | 15 | 44 | 68 |
| Can | Regrasp | Transport | 0 | 0 | 19 | 19 |
| Can | Regrasp | Insertion | 0 | 1 | 3 | 4 |
| Can | Slip | Transport | 19 | 36 | 46 | 101 |
| Can | Slip | Insertion | 5 | 19 | 17 | 41 |
| Can | Drop | Transport | 0 | 0 | 16 | 16 |
| Can | Drop | Insertion | 0 | 2 | 11 | 13 |
| Can | Insertion retry | Insertion | 7 | 29 | 27 | 63 |

| Task | Skill | Events per demo p10 / p50 / p90 | Demos with regrasp / slip / drop / retry |
|---|---|---|---|
| Square | Better | 0 / 1 / 2 | 2 / 59 / 1 / 9 |
| Square | Okay | 0 / 1 / 3 | 24 / 46 / 5 / 15 |
| Square | Worse | 0 / 1.5 / 4 | 26 / 57 / 9 / 36 |
| Can | Better | 0 / 0 / 1 | 0 / 14 / 0 / 7 |
| Can | Okay | 0 / 1 / 2 | 1 / 37 / 2 / 28 |
| Can | Worse | 0 / 1 / 3.1 | 12 / 32 / 17 / 26 |

Recovery duration p50 frames, ordered better / okay / worse:

| Task | Regrasp | Slip | Drop | Insertion retry |
|---|---|---|---|---|
| Square | 20.5 / 16 / 26 | 12 / 12 / 12 | 69 / 91 / 99 | 16 / 22 / 27 |
| Can | N/A / 94 / 25.5 | 11 / 12 / 12 | N/A / 99 / 176 | N/A / 19 / 9 |

Spearman correlation between event count and demo length was `0.248` for
Square (`−0.117 / 0.134 / 0.289` by better / okay / worse) and `0.251` for
Can (`0.181 / −0.221 / 0.236`).

## D-c — grasp modes and subsequent outcomes

Mode keys are 1 cm hand-relative position bins; Square appends a 15° relative
yaw bin. Modes with fewer than five demos were merged into `other`. Skill
counts are better / okay / worse. Remaining frames are median frames from
lift to success; recovery and insertion-retry columns are demo fractions.

### Square

| Mode bin | Demos | Skill counts | Remaining p50 | Any recovery | Insertion retry |
|---|---:|---|---:|---:|---:|
| other | 181 | 52 / 66 / 63 | 121 | 72.4% | 19.9% |
| (5,0,1,12) | 15 | 6 / 6 / 3 | 85 | 60.0% | 20.0% |
| (-7,0,-1,0) | 14 | 9 / 3 / 2 | 119 | 71.4% | 28.6% |
| (6,0,0,12) | 14 | 0 / 2 / 12 | 153.5 | 64.3% | 35.7% |
| (5,-1,1,12) | 13 | 6 / 7 / 0 | 96 | 46.2% | 0.0% |
| (6,-1,1,12) | 10 | 3 / 5 / 2 | 102.5 | 80.0% | 10.0% |
| (-7,-1,-1,0) | 9 | 5 / 0 / 4 | 114 | 77.8% | 33.3% |
| (-7,0,0,0) | 9 | 4 / 5 / 0 | 83 | 88.9% | 33.3% |
| (-6,0,0,0) | 7 | 1 / 2 / 4 | 127 | 42.9% | 14.3% |
| (-7,-1,0,0) | 7 | 3 / 0 / 4 | 94 | 100.0% | 0.0% |
| (-7,1,0,0) | 7 | 4 / 3 / 0 | 74 | 85.7% | 14.3% |
| (5,0,0,12) | 7 | 2 / 1 / 4 | 140 | 71.4% | 28.6% |
| (6,0,1,12) | 7 | 5 / 0 / 2 | 70 | 85.7% | 14.3% |

### Can

| Mode bin | Demos | Skill counts | Remaining p50 | Any recovery | Insertion retry |
|---|---:|---|---:|---:|---:|
| other | 50 | 7 / 20 / 23 | 71 | 62.0% | 16.0% |
| (-1,0,1) | 36 | 23 / 9 / 4 | 64 | 30.6% | 22.2% |
| (0,0,1) | 33 | 14 / 9 / 10 | 67 | 33.3% | 21.2% |
| (-1,0,2) | 32 | 10 / 19 / 3 | 72 | 43.8% | 18.8% |
| (0,0,2) | 24 | 13 / 7 / 4 | 66 | 33.3% | 12.5% |
| (0,-1,1) | 23 | 2 / 4 / 17 | 98 | 52.2% | 39.1% |
| (1,-1,1) | 15 | 0 / 1 / 14 | 92 | 53.3% | 33.3% |
| (-1,-1,1) | 14 | 4 / 3 / 7 | 68 | 57.1% | 35.7% |
| (-1,-1,2) | 13 | 8 / 5 / 0 | 65 | 30.8% | 7.7% |
| (1,0,1) | 13 | 1 / 2 / 10 | 89 | 46.2% | 0.0% |
| (-1,0,3) | 11 | 5 / 4 / 2 | 66 | 54.5% | 18.2% |
| (0,-1,2) | 9 | 4 / 4 / 1 | 62 | 22.2% | 11.1% |
| (-2,-1,2) | 8 | 1 / 4 / 3 | 68 | 62.5% | 37.5% |
| (0,0,3) | 8 | 2 / 5 / 1 | 64.5 | 50.0% | 12.5% |
| (-2,0,1) | 6 | 5 / 1 / 0 | 52.5 | 0.0% | 0.0% |
| (-2,0,3) | 5 | 1 / 3 / 1 | 54 | 100.0% | 40.0% |

## D-d — matching nodes and faster alternatives

Rates use eligible nodes as the denominator. “Matched” means at least one
other-demo match; “faster” means the best eligible `τ + Λ + C_own` is less
than own remaining length. Reduction shows p50 / p90 frames among faster
alternatives. “Avoid recovery” is the fraction of own nodes with a future
D-b event for which a faster alternative has no future event.

| Task | Skill | Phase | Eligible nodes | Matched | Faster | Reduction p50 / p90 | Avoid recovery |
|---|---|---|---:|---:|---:|---:|---:|
| Square | Better | Approach | 1,188 | 84.6% | 28.7% | 39.3 / 108.8 | 20.9% (616) |
| Square | Better | Transport | 805 | 98.9% | 44.7% | 15.6 / 57.8 | 41.7% (475) |
| Square | Better | Insertion | 962 | 73.6% | 3.8% | 10.4 / 29.4 | 3.4% (322) |
| Square | Okay | Approach | 1,365 | 88.4% | 61.8% | 60.4 / 175.3 | 30.9% (780) |
| Square | Okay | Transport | 1,128 | 90.0% | 63.3% | 31.0 / 91.7 | 56.2% (639) |
| Square | Okay | Insertion | 1,584 | 51.5% | 6.6% | 13.9 / 96.1 | 9.4% (339) |
| Square | Worse | Approach | 1,968 | 82.6% | 64.2% | 117.0 / 304.2 | 42.0% (1,261) |
| Square | Worse | Transport | 1,507 | 82.0% | 61.0% | 54.7 / 166.6 | 66.4% (875) |
| Square | Worse | Insertion | 2,298 | 48.0% | 10.7% | 24.3 / 215.4 | 21.8% (455) |
| Can | Better | Approach | 1,298 | 73.8% | 22.5% | 14.4 / 47.9 | 23.9% (247) |
| Can | Better | Transport | 994 | 97.7% | 1.7% | 8.4 / 21.3 | 9.7% (175) |
| Can | Better | Insertion | 168 | 39.3% | 0.0% | — | 0.0% (3) |
| Can | Okay | Approach | 1,698 | 80.8% | 44.9% | 40.4 / 88.3 | 30.5% (702) |
| Can | Okay | Transport | 1,133 | 85.0% | 2.6% | 4.2 / 145.5 | 4.9% (388) |
| Can | Okay | Insertion | 277 | 35.0% | 0.4% | 133.2 / 133.2 | 5.9% (17) |
| Can | Worse | Approach | 2,238 | 72.6% | 62.9% | 109.4 / 360.6 | 63.7% (975) |
| Can | Worse | Transport | 2,137 | 54.8% | 18.7% | 18.7 / 83.0 | 42.6% (566) |
| Can | Worse | Insertion | 560 | 40.4% | 0.9% | 21.4 / 200.6 | 6.7% (60) |

Candidate rules were: approach = same 2 cm world-XY cell and Square 15° yaw
cell; transport = hand-relative position within 1 cm and relative orientation
within 10°, nearest 64 by EEF XYZ; insertion = target-relative XYZ within
5 mm and Square yaw within 5°.

## D-e — Square policy failures at 250k

Each checkpoint used reset seeds 0–49. Graph V1 was evaluated at N=1 and
N=32; TD was evaluated at N=32. N values use the same deterministic 32-noise
proposal batch and its prefix. Each episode's NPZ stores observations,
selected chunks, candidate chunks, candidate scores, and both critic heads.
Success is `successes/50`; successful length is p50 over successful episodes.
Failure counts below are percentages among failures.

| Checkpoint / N | Success | Successful length p50 | Failed to grasp | Dropped after lift | Never within 5 cm | Insertion timeout | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph V1 / 1 | 31/50 (62%) | 251 | 5 (26.3%) | 6 (31.6%) | 2 (10.5%) | 6 (31.6%) | 0 |
| Graph V1 / 32 | 12/50 (24%) | 150.5 | 10 (26.3%) | 13 (34.2%) | 1 (2.6%) | 14 (36.8%) | 0 |
| TD / 32 | 5/50 (10%) | 143 | 23 (51.1%) | 13 (28.9%) | 1 (2.2%) | 8 (17.8%) | 0 |

Score-range and selected-head disagreement are shown as `mean / p50`. “Pooled”
uses all decision steps; “episode means” gives the mean / p50 across per-episode
decision means.

| Checkpoint / N | Q̂ range pooled | Q̂ range episode means | `|Q1−Q2|` pooled | `|Q1−Q2|` episode means |
|---|---:|---:|---:|---:|
| Graph V1 / 1 | 0 / 0 | 0 / 0 | 6.730 / 4.563 | 6.326 / 5.175 |
| Graph V1 / 32 | 28.465 / 23.987 | 28.762 / 27.498 | 5.097 / 2.738 | 4.766 / 4.363 |
| TD mean / 32 | 5.752 / 4.634 | 5.668 / 5.396 | 2.684 / 0.886 | 2.586 / 1.368 |

For seeds where graph N=1 succeeded and N=32 failed, the first phase-trace
divergence was:

| Reset seed | Step | N=1 phase → N=32 phase |
|---:|---:|---|
| 5 | 58 | Approach → grasp |
| 6 | 65 | Approach → grasp |
| 8 | 39 | Approach → grasp |
| 10 | 76 | Grasp → approach |
| 11 | 45 | Approach → grasp |
| 15 | 58 | Approach → grasp |
| 17 | 69 | Approach → grasp |
| 21 | 66 | Approach → grasp |
| 24 | 61 | Approach → grasp |
| 25 | 55 | Approach → grasp |
| 26 | 79 | Approach → grasp |
| 27 | 56 | Approach → grasp |
| 31 | 51 | Grasp → approach |
| 34 | 105 | Approach → grasp |
| 35 | 49 | Approach → grasp |
| 36 | 51 | Approach → grasp |
| 37 | 74 | Approach → grasp |
| 38 | 66 | Approach → grasp |
| 40 | 68 | Approach → grasp |
| 43 | 61 | Approach → grasp |
| 45 | 46 | Approach → grasp |
| 46 | 41 | Approach → grasp |
| 47 | 1 | Approach → transport |
| 49 | 112 | Approach → grasp |

There were 24 such paired seeds; first-divergence step p10 / p50 / p90 was
42.2 / 59.5 / 78.1.

## C — TD min aggregation versus v2.0h mean and graph

All entries use the same 50 reset seeds. Success is successes/50; length is
successful-episode p50. The final column is the mean / p50 of per-episode
means for the selected action's `|Q1−Q2|`.

| Checkpoint | Method / aggregation | N | Success | Length p50 | `|Q1−Q2|` episode means |
|---:|---|---:|---:|---:|---:|
| 200k | TD mean (v2.0h) | 4 | 12/50 (24%) | 148.5 | 1.511 / 1.059 |
| 200k | TD mean (v2.0h) | 32 | 1/50 (2%) | 131 | 2.352 / 1.606 |
| 200k | TD min (v2.0i) | 4 | 16/50 (32%) | 190 | 1.034 / 0.796 |
| 200k | TD min (v2.0i) | 32 | 3/50 (6%) | 131 | 1.750 / 0.809 |
| 200k | Graph (v2.0h) | 4 | 19/50 (38%) | 163 | 4.844 / 4.334 |
| 200k | Graph (v2.0h) | 32 | 11/50 (22%) | 182 | 4.819 / 4.176 |
| 250k | TD mean (v2.0h) | 4 | 10/50 (20%) | 142.5 | 1.546 / 1.001 |
| 250k | TD mean (v2.0h) | 32 | 6/50 (12%) | 128 | 2.537 / 1.281 |
| 250k | TD min (v2.0i) | 4 | 20/50 (40%) | 173 | 0.955 / 0.662 |
| 250k | TD min (v2.0i) | 32 | 7/50 (14%) | 217 | 1.921 / 0.985 |
| 250k | Graph (v2.0h) | 4 | 27/50 (54%) | 168 | 4.860 / 3.898 |
| 250k | Graph (v2.0h) | 32 | 12/50 (24%) | 150.5 | 4.766 / 4.363 |
| 300k | TD mean (v2.0h) | 4 | 18/50 (36%) | 159 | 1.430 / 1.015 |
| 300k | TD mean (v2.0h) | 32 | 5/50 (10%) | 183 | 2.120 / 1.673 |
| 300k | TD min (v2.0i) | 4 | 9/50 (18%) | 158 | 1.586 / 1.009 |
| 300k | TD min (v2.0i) | 32 | 4/50 (8%) | 241 | 1.592 / 1.127 |
| 300k | Graph (v2.0h) | 4 | 16/50 (32%) | 162 | 5.318 / 4.429 |
| 300k | Graph (v2.0h) | 32 | 19/50 (38%) | 159 | 4.121 / 3.684 |

## Artifacts

- D-a–D-d summaries: `outputs/robomimic/{square,can}_mh/v20i/data_analysis.json`
- D-e episode results: `outputs/robomimic/square_mh/v20i/eval/{graph,td}_step_250000.json`
- D-e per-episode observations and candidate traces:
  `outputs/robomimic/square_mh/v20i/rollouts/`
- C min-aggregation results: `outputs/robomimic/square_mh/v20i/eval/td_min_step_{200000,250000,300000}.json`
- Timing, caps, and abort records: `outputs/robomimic/{square,can}_mh/v20i/logs/`
- Reproduction commands: [RUN_v2.0i.md](RUN_v2.0i.md)

## 관찰 요약

- Worse−better 중앙 구간 길이 차이는 Can 접근 `+50.5`프레임, Square 삽입 `+40.5`프레임이 가장 컸다.
- 회복 사건은 Can 운반 구간에 136건, Square 삽입 구간에 290건 기록됐다.
- 더 빠른 대안 비율이 가장 높은 구간은 Square에서 운반(57.9%), Can에서 접근(47.1%)이었다.
- 정책 실패 유형 최다는 TD N=32의 파지 실패 23/45, graph N=32의 삽입 시간초과 14/38였고, graph N=1은 놓기 6건과 삽입 시간초과 6건이 같았다.

## push 명령

- QC (`graph-critic`) pending: `2344dc3 Add graph-advantage BC weights for v2.0g`; `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits:
  - `61bf75a Record v2.0i stitching and failure analysis`
  - `fc27f8b Fix v2.0i pooled head disagreement indexing`
  - `9280d04 Record pooled v2.0i rollout diagnostics`
  - `f23e5e3 Fix v2.0i grasp phase threshold from observed data`
  - `a110610 Add v2.0i stitching data and failure analysis`
  - `5278436 Record v2.0h candidate-count sweep results`
  - `b3c02eb Score only requested v2.0h candidate prefixes`
  - `9a800db Add v2.0h nested candidate-count evaluation`
  - `3204b4e List v2.0g pending push commits`
  - `fbaec2d Record v2.0g graph advantage and Square results`
  - `c170078 Implement v2.0g weighted BC and Square settling`
  - `30f3957 Record v2.0f corrected robomimic pose results`
  - `87ca7be Collect v2.0f final success lengths`
  - `08cace2 Align v2.0f targets with QC chunk validity`
  - `6911a11 Handle empty v2.0f G1 source sets`
  - `065382d Mask held-out v2.0f graph targets correctly`
  - `49daf80 Read v2.0f pose from wrapped robosuite simulator`
  - `0a6ca3c Initialize robomimic observations in v2.0f pose audit`
  - `0c4a4f8 Implement v2.0f corrected robomimic pose workflow`
  - `c93337b Record v2.0e reset and movement gate results`
  - `e9172dc Fix v2.0e QC import path`
  - `8c0f6cd Add v2.0e robomimic reset movement diagnostics`
  - `a7d911f Record v2.0d robomimic switch gate results`
  - `62dccf5 Use direct potential for v2.0d pre-move G1 states`
  - `7966b15 Build v2.0d switch graph and G1 diagnostics`
  - `54f7564 Scan v2.0d first movement after frame three`
  - `f96c1c1 Add v2.0d pre-movement S1 gate`
  - `5949daa Add v2.0d robomimic contract inspection`
  - `7c14603 Record v2.0c Can S1 stop results`
  - `573611e Audit v2.0c relative position conventions`
  - `26f3fd6 Correct robomimic events for v2.0c`
  - `636b31a List v2.0b pending push commits`
  - `107a23c Record v2.0b robomimic S1 gate results`
  - `041dc2d Count v2.0b grasp predicates separately from primitives`
  - `900c7a9 Revise robomimic grasp events for v2.0b`
  - `7776f90 Record v2.0 S1 stop results`
  - `15add55 Copy v2.0 initial pose samples before state replay`
  - `71b7bd9 Replay v2.0 pose samples in demo-specific models`
  - `2a1007d Guard robomimic simulator cleanup in S1`
  - `c00535f Load v2.0 adapter outside QC env package shadowing`
  - `4f7e1dc Implement v2.0 robomimic MH graph workflow`
  - `eb57bfa Record v1.9g graph monotonicity results`
  - `1ab2395 Match v1.9g trajectory sampling to v1.9f`
  - `a7a1975 Implement v1.9g simplified cube graphs`
  - `4e998a4 Record v1.9f QC graph diagnostics`
  - `7ddcadb Restrict v1.9f T ranking states to successes`
  - `486b148 Serialize unmatched v1.9f costs as null`
  - `ba07e1e Record cube task success in v1.9f rollouts`
  - `4088258 Write v1.9f evaluation summary to file`
  - `fab3db3 Fix v1.9f evaluation artifact paths`
  - `4cbd490 Add v1.9f checkpoint diagnostics`
  - `96db121 Record v1.9e robot-conditioned graph results`
  - `18c21ef Implement v1.9e robot-conditioned layout potentials`
  - This push-list update commit is current `HEAD`; its hash/title is printed by the command below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
