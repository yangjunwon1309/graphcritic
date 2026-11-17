Dataset: robomimic v0.1 MH low_dim, Square (300 demonstrations; v2.0g 250k checkpoints).

# Graph Critic v2.0j — early-grasp hypothesis measurements

Date: 2026-11-17
Branch: `quasi_develop`; QC fork: `graph-critic`

## Scope and conventions

This was an observational analysis only. No training, graph construction, or
checkpoint modification was performed. The rollout data are the 50-seed v2.0i
Square graph N=1, graph N=32, and TD N=32 episodes. A3 used the v2.0g graph V1
and QC TD checkpoints at 250k.

The measured fields were hand-relative position `obs[9:12]`, relative
quaternion `obs[12:16]` (xyzw), world object position `obs[16:19]`, and EEF
world position `obs[0:3]`. Opening is `obs[7]−obs[8]`; the reference closed
opening threshold is 0.06. Closing onset for both data and rollouts is instead
the first action transition into the calibrated closing command. Across all
80,731 Square transitions, action[6] had Pearson correlation −0.279 with the
next opening change; mean opening change was −0.000454 for positive action[6]
and +0.000640 for negative action[6]. Therefore positive action[6] is treated
as closing, and `action[6] > 0` marks a closing command. Relative yaw is from
the xyzw relative quaternion. A2 distances use the four features
`(relative xyz, relative yaw)`, standardized by the 300 data closing-state
means and sample standard deviations.

## Commits, clean state, and checks

| Stage | Root execution commit | QC execution commit | Start state |
|---|---|---|---|
| A2, A1, A3 graph, A3 TD | `eb39849` | `2344dc3b8d4bc9234137038c9f4eaf6f1ef08828` | Root, QC, FQL, DQC all clean |
| A1 close-offset enrichment | `8255ec6` | unchanged | All four repositories clean |
| A1 same-state comparison implementation | `b69fdd8` | unchanged | All four repositories clean |
| Final A1 rerun with compact rollout summaries | `5f3c7af` | unchanged | All four repositories clean |

An initial interpreter attempt used the base Python, which lacked `psutil` and
exited before importing the analysis or reading data. The successful stages
used `.pixi/envs/bench/bin/python`. The first A1 calculation used the later
phase-label divergence, where paired rollout states had already separated. It
is superseded by the same-reset decision comparison below and preserved at
`outputs/robomimic/square_mh/v20j/intermediate/a1_phase_divergence_superseded.json`.
The earlier close-offset artifact remains under
`outputs/robomimic/square_mh/v20j/intermediate/a1_pre_close_offset/`.

| Check | Result |
|---|---|
| `python -m py_compile experiments/v20j_grasp_analysis.py` | Passed |
| `git diff --check` | Passed |
| Pytest | Not run |
| Training / checkpoint writes | None |
| RSS watchdog aborts in completed stages | None |

## Memory policy and stage timings

Each stage ran alone in its own user systemd scope. Before each launch,
`MemoryMax=min(40% × MemAvailable, 12 GiB)` was recalculated. A one-second
psutil watcher summed the Python process and descendants and wrote an abort
JSON before terminating above 80% of the cap. Each process used
`/usr/bin/time -v` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

| Stage / attempt | MemoryMax | Wall time | `/usr/bin/time -v` max RSS | Exit |
|---|---:|---:|---:|---:|
| Base-Python interpreter failure | 4,770,452,275 B | 0.10 s | 30,568 KiB | 1; missing `psutil`, no data loaded |
| A2 data baseline and rollout summaries | 4,773,283,430 B | 3.86 s | 196,768 KiB | 0 |
| A1 phase-divergence comparison (superseded) | 4,783,187,558 B | 0.77 s | 78,324 KiB | 0 |
| A3 graph V1 forward pass | 4,772,893,491 B | 3:01.39 | 2,148,100 KiB | 0 |
| A3 TD forward pass | 4,786,298,880 B | 3:00.45 | 2,142,848 KiB | 0 |
| A1 close-offset enrichment | 4,765,813,964 B | 0.76 s | 78,300 KiB | 0 |
| A1 shared-reset decision comparison | 4,771,155,148 B | 0.86 s | 77,644 KiB | 0 |

The largest process-tree readings from the one-second watcher were 191,848,448
B (A2), 79,568,896 B (A1), 2,266,927,104 B (graph), 2,217,414,656 B (TD),
and 79,601,664 B (A1 enrichment). The corrected A1 watcher peak was
79,568,896 B; all were below their 80% thresholds.

## A1 — same-state candidate choice at reset

The 24 paired seeds are the v2.0i graph episodes where N=1 succeeded and
N=32 failed. Their reset observations are equal, so the first decision at step
0 is the shared-state choice point. The selected N=32 candidate is compared
with candidate 0 from its stored 32-candidate batch. Candidate 0 uses the same
folded proposal-noise key as the N=1 proposal. Actor outputs are not
bit-identical across batch sizes: the N=1 executed chunk versus N=32 candidate
0 maximum absolute action difference had p50 / p90 / max
`0.000491 / 0.000832 / 0.002200`; 22/24 were within `1e−3`, and 0/24
within `1e−6`. Reset observations matched in 24/24 pairs, with max absolute
difference 0. The later v2.0i phase-label divergence occurred at step p10 /
p50 / p90 `42.2 / 59.5 / 78.1`; it is retained only as context and is not
used for this same-state candidate comparison.

| Quantity at shared reset decision (24 seeds) | N=32 selected | Candidate 0 |
|---|---:|---:|
| Candidate index, p10 / p50 / p90 | 5.3 / 17.5 / 30.7 | 0 |
| Chunk mean action[6], p50 | −0.9910 | −0.9917 |
| Closing-command steps per 5-action chunk, p50 / p90 | 0 / 0 | 0 / 0 |
| Any closing command | 1/24 | 0/24 |
| Translation command norm sum × 0.05 m, p50 / p90 | 0.122 / 0.195 m | 0.076 / 0.127 m |
| Observed EEF path length, p50 / p90 | 0.0240 / 0.0333 m | 0.0155 / 0.0246 m* |
| Critic score: selected − candidate 0, p10 / p50 / p90 | +5.054 / +11.337 / +21.452 | — |
| `|Q1−Q2|`, p10 / p50 / p90 | 0.322 / 2.078 / 5.384 | 0.576 / 4.886 / 10.019 |

N=32 selected candidate index was nonzero in all 24 pairs. Its chunk had more
closing-command steps than candidate 0 in 1 pair, the same count in 23, and
fewer in 0. *Candidate 0 has no separately executed path in N=32; the listed
path is the N=1 executed first-chunk path, whose action is the same-noise
proposal with the numeric differences above. Translation command norm is a
scaled command magnitude; the EEF path is measured from the recorded rollout.

Mean hand-relative position norm and relative yaw around the shared decision
(all 24 seeds; offsets −10…−1 are unavailable because the decision is at reset;
per-seed traces for all offsets are in `a1_divergence.json`):

| Offset from same-state decision (steps) | N=1 position norm mean (m) | N=32 position norm mean (m) | N=1 relative yaw mean (rad) | N=32 relative yaw mean (rad) |
|---:|---:|---:|---:|---:|
| −10 | — | — | — | — |
| −5 | — | — | — | — |
| 0 | 0.2071 | 0.2071 | 0.0328 | 0.0328 |
| +5 | 0.2424 | 0.2367 | 0.0125 | 0.0195 |
| +10 | 0.2292 | 0.2104 | −0.2677 | −0.2842 |
| +15 | 0.2071 | 0.1848 | −0.2928 | −0.3371 |
| +20 | 0.1861 | 0.1622 | −0.3234 | −0.3959 |

## A2 — closing-state distance from demonstration data

All 300 data demonstrations had a closing-command start. Its frame p10 / p50 /
p90 was 62.9 / 92.0 / 165.2. The standardized demonstration-state leave-one-
out 5-nearest-neighbor mean-distance p10 / p50 / p90 was 0.100 / 0.167 / 0.414.
Rollout distance is the mean distance to the five nearest demonstration
closing states. Its percentile is relative to the data leave-one-out distance
distribution. Rows with no closing command have no feature distance and are
counted separately.

| Condition | Outcome | n with closing start | Distance p50 / p90 | Data LOO percentile >95% | Close-start step p50 | World EEF–object distance p50 (m) |
|---|---|---:|---:|---:|---:|---:|
| Graph N=1 | Success | 31 | 0.197 / 0.299 | 6.5% | 99 | 0.0701 |
| Graph N=1 | Failure | 19 | 0.387 / 1.020 | 26.3% | 94 | 0.0485 |
| Graph N=32 | Success | 12 | 0.189 / 0.588 | 16.7% | 55 | 0.0670 |
| Graph N=32 | Failure | 37 | 0.385 / 0.836 | 21.6% | 60 | 0.0567 |
| TD N=32 | Success | 5 | 0.449 / 0.712 | 20.0% | 34 | 0.0405 |
| TD N=32 | Failure | 45 | 0.511 / 0.889 | 42.2% | 37 | 0.0589 |

| Condition | Episodes with no closing-command start |
|---|---:|
| Graph N=1 | 0/50 |
| Graph N=32 | 1/50 |
| TD N=32 | 0/50 |

## A3 — critic scores for early-close counterfactuals

For each data demo, the comparison state is 1, 2, or 3 five-action chunks
before its first closing command. The counterfactual replaces only action[6]
in the five-action data chunk with the calibrated close value (+1). The actor
proposed 32 fixed-seed candidates at that state. A positive counterfactual
minus data score means the critic scores the early-close chunk higher. Graph
uses `−max(softplus(Q heads))`; TD uses mean Q heads.

| Critic | Chunks before close | States | Counterfactual scored higher | Score difference p50 | BC candidates with any close command | Critic-selected candidate closes |
|---|---:|---:|---:|---:|---:|---:|
| Graph V1 250k | 1 | 299 | 63.5% | +1.546 | 40.0% | 74.2% |
| Graph V1 250k | 2 | 299 | 62.9% | +2.812 | 24.0% | 57.9% |
| Graph V1 250k | 3 | 299 | 64.9% | +3.560 | 13.1% | 38.8% |
| TD 250k | 1 | 299 | 94.0% | +1.522 | 40.0% | 92.0% |
| TD 250k | 2 | 299 | 91.3% | +1.534 | 24.1% | 78.9% |
| TD 250k | 3 | 299 | 91.6% | +1.590 | 13.1% | 53.5% |

The graph V1 target-cost change is `C(first closing-action row) −
C(previous row)`. There were 289 finite adjacent pairs; p10 / p50 / p90 was
−1 / −1 / −1 step.

## Observed facts

- At the shared reset decision, N=32 selected a nonzero candidate in 24/24 pairs. Its selected chunk contained a close command in 1/24 pairs; candidate 0 contained one in 0/24. Reset observations matched in 24/24 pairs. The later phase-label divergence was at step p10 / p50 / p90 `42.2 / 59.5 / 78.1`.
- Among failures, the fraction above the data closing-state LOO 95th percentile was 26.3% for graph N=1, 21.6% for graph N=32, and 42.2% for TD N=32.
- Early-close counterfactuals scored higher than data chunks in 63.5–64.9% of graph states and 91.3–94.0% of TD states; critic-selected candidates contained a close command in 38.8–74.2% of graph states and 53.5–92.0% of TD states.

## Artifacts

- A2 baseline and per-episode distances: `outputs/robomimic/square_mh/v20j/a2_out_of_distribution.json`
- A1 per-seed chunks and relative-state samples: `outputs/robomimic/square_mh/v20j/a1_divergence.json`
- A3 statewise graph and TD comparisons: `outputs/robomimic/square_mh/v20j/a3_graph.json`, `a3_td.json`
- Logs and caps: `outputs/robomimic/square_mh/v20j/logs/`
- Initial base-Python import failure record: `outputs/robomimic/square_mh/v20j/logs/intermediate/a2_base_python_failure.log`
- Reproduction commands: [RUN_v2.0j.md](RUN_v2.0j.md)

## push 명령

- QC (`graph-critic`): `2344dc3 Add graph-advantage BC weights for v2.0g`; `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits:
  - `18c21ef Implement v1.9e robot-conditioned layout potentials`
  - `96db121 Record v1.9e robot-conditioned graph results`
  - `4cbd490 Add v1.9f checkpoint diagnostics`
  - `fab3db3 Fix v1.9f evaluation artifact paths`
  - `4088258 Write v1.9f evaluation summary to file`
  - `ba07e1e Record cube task success in v1.9f rollouts`
  - `486b148 Serialize unmatched v1.9f costs as null`
  - `7ddcadb Restrict v1.9f T ranking states to successes`
  - `4e998a4 Record v1.9f QC graph diagnostics`
  - `a7a1975 Implement v1.9g simplified cube graphs`
  - `1ab2395 Match v1.9g trajectory sampling to v1.9f`
  - `eb57bfa Record v1.9g graph monotonicity results`
  - `4f7e1dc Implement v2.0 robomimic MH graph workflow`
  - `c00535f Load v2.0 adapter outside QC env package shadowing`
  - `2a1007d Guard robomimic simulator cleanup in S1`
  - `71b7bd9 Replay v2.0 pose samples in demo-specific models`
  - `15add55 Copy v2.0 initial pose samples before state replay`
  - `7776f90 Record v2.0 S1 stop results`
  - `900c7a9 Revise robomimic grasp events for v2.0b`
  - `041dc2d Count v2.0b grasp predicates separately from primitives`
  - `107a23c Record v2.0b robomimic S1 gate results`
  - `636b31a List v2.0b pending push commits`
  - `26f3fd6 Correct robomimic events for v2.0c`
  - `573611e Audit v2.0c relative position conventions`
  - `7c14603 Record v2.0c Can S1 stop results`
  - `5949daa Add v2.0d robomimic contract inspection`
  - `f96c1c1 Add v2.0d pre-movement S1 gate`
  - `54f7564 Scan v2.0d first movement after frame three`
  - `7966b15 Build v2.0d switch graph and G1 diagnostics`
  - `62dccf5 Use direct potential for v2.0d pre-move G1 states`
  - `a7d911f Record v2.0d robomimic switch gate results`
  - `8c0f6cd Add v2.0e robomimic reset movement diagnostics`
  - `e9172dc Fix v2.0e QC import path`
  - `c93337b Record v2.0e reset and movement gate results`
  - `0c4a4f8 Implement v2.0f corrected robomimic pose workflow`
  - `0a6ca3c Initialize robomimic observations in v2.0f pose audit`
  - `49daf80 Read v2.0f pose from wrapped robosuite simulator`
  - `065382d Mask held-out v2.0f graph targets correctly`
  - `6911a11 Handle empty v2.0f G1 source sets`
  - `08cace2 Align v2.0f targets with QC chunk validity`
  - `87ca7be Collect v2.0f final success lengths`
  - `30f3957 Record v2.0f corrected robomimic pose results`
  - `c170078 Implement v2.0g weighted BC and Square settling`
  - `fbaec2d Record v2.0g graph advantage and Square results`
  - `3204b4e List v2.0g pending push commits`
  - `9a800db Add v2.0h nested candidate-count evaluation`
  - `b3c02eb Score only requested v2.0h candidate prefixes`
  - `5278436 Record v2.0h candidate-count sweep results`
  - `a110610 Add v2.0i stitching data and failure analysis`
  - `f23e5e3 Fix v2.0i grasp phase threshold from observed data`
  - `9280d04 Record pooled v2.0i rollout diagnostics`
  - `fc27f8b Fix v2.0i pooled head disagreement indexing`
  - `61bf75a Record v2.0i stitching and failure analysis`
  - `22a8c04 List v2.0i report commit for push`
  - `b173638 Add v2.0j early-grasp analysis`
  - `eb39849 Use bench interpreter for v2.0j stages`
  - `8255ec6 Record v2.0j chunk close onset offsets`
  - `255d52f Record v2.0j early-grasp analysis`
  - `b69fdd8 Compare v2.0j choices at shared reset states`
  - `5f3c7af Keep only v2.0j A1 rollout summaries`
  - This results-report commit is current `HEAD`; its hash and title are printed by the command below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
