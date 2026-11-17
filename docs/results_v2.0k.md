# Graph Critic v2.0k — Square neighbor-action contrast

Date: 2026-11-18  
Branch: `quasi_develop`; QC fork: `graph-critic`

## Decision summary

The C0 audit found no tested robot-position tolerance with neighbor coverage
above 30% of eligible nodes. Per the specified fallback, P1 used εₚ=2 cm and
7,847 row-aligned contrast pairs. P1 completed 300k updates. In the nested
evaluation, N=4 reached 34% at 200k, N=1 reached 58% at 250k, and N=1/N=4
both reached 46% at 300k. At 250k the held-out BC-candidate curve was 68%,
above all three nested-sweep results (58%, 50%, 38%).

At P1 checkpoint 250k, the early-close counterfactual scored better than the
data action in 36.1–37.5% of the tested states. These are single-seed results.

## Commits, clean state, and checks

| Repository / stage | Revision | Start state |
|---|---|---|
| Root, initial C0 attempt | `7b3a27a` | Root, QC, FQL, DQC clean |
| Root, corrected C0 and all canonical stages | `b9ff0753bf6d4484a662cc1057f7b5d848720351` (`quasi_develop`) | All four worktrees clean before every stage |
| QC | `bdb8cc7239f443977e586ffef9924e1b5b146c85` (`graph-critic`) | Clean |
| FQL | `e8cd16eb490332924dfa2492097219f181765933` (detached, `origin/master`) | Clean |
| DQC | `341c52956ac445238cf95d71817451c4531efd7e` (`graph-critic`) | Clean |

Root commits added the C0 builder / evaluation reuse support and then filtered
unreachable target nodes after the first C0 serialization attempt exposed
non-finite results. QC adds the contrast-pair loader and critic regression
term. No FQL or DQC files changed. The root submodule pointer records the QC
implementation commit.

| Check | Result |
|---|---|
| `tests/test_v20k.py` | 4 passed, 3 upstream deprecation warnings |
| `py_compile` for C0, evaluator, A3, QC loader/agent, and tests | Passed |
| `git diff --check` | Passed before implementation commits |
| QC contrast-pair loader validation | Passed; 7,847 pairs, 80,731 observations |
| Pair order / content hashes / loss mask | Validated before training |
| RSS watchdog aborts in completed canonical stages | None |

The first C0 attempt exited during JSON serialization because unreachable
continuation costs produced non-finite diagnostic deltas. The node filter was
corrected and the canonical C0 output was regenerated. The failed attempt and
its log remain under the v20k output tree.

## Memory policy and stage timing

Every stage used its own process and user systemd scope. Before each launch,
`MemoryMax=min(40% × MemAvailable, 12 GiB)` was recalculated. A one-second
psutil process-tree watcher stopped a stage above 80% of the cap and wrote an
abort JSON. Stages used `/usr/bin/time -v`; `XLA_PYTHON_CLIENT_PREALLOCATE=false`
was set. The bench interpreter was used throughout. No canonical stage
triggered the watcher.

| Stage / attempt | MemoryMax | Wall time | Maximum RSS | Exit / note |
|---|---:|---:|---:|---|
| Initial C0 serialization attempt | 4,775,251,148 B | 36.23 s | 230,648 KiB | 1; non-finite diagnostic JSON, superseded |
| C0 diagnosis | 4,782,419,148 B | 1.04 s | 28,920 KiB | 0 |
| Corrected C0 / pair generation | 4,766,230,118 B | 35.24 s | 229,544 KiB | 0 |
| Pair loader validation | 4,776,638,873 B | 8.08 s | 1,739,992 KiB | 0 |
| Final tests | 4,783,975,628 B | 6.07 s | 900,252 KiB | 0 |
| Final `py_compile` | 4,762,471,628 B | 1.04 s | 15,596 KiB | 0 |
| P1 training, 300k | 4,775,328,153 B | 2:03:58 | 2,549,900 KiB | 0 |
| P1 checkpoint 200k N sweep | 4,807,596,441 B | 22:54.79 | 2,474,616 KiB | 0 |
| P1 checkpoint 250k N sweep | 4,747,252,531 B | 19:41.62 | 2,465,908 KiB | 0 |
| P1 checkpoint 300k N sweep | 4,686,261,452 B | 20:27.97 | 2,473,136 KiB | 0 |
| P1 checkpoint 250k A3 | 4,705,591,296 B | 3:02.15 | 2,148,696 KiB | 0 |

The final C0 stage used 11.10 GiB `MemAvailable`; the P1 training stage used
11.12 GiB. Stage-specific memory samples and full `/usr/bin/time -v` records
are in `outputs/robomimic/square_mh/v20k/logs/`.

## C0 — neighbor audit and epsilon choice

The audit used the Square MH low_dim dataset
`robomimic:square-mh-low_dim:da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d`,
v2.0g Square graph V1 costs/target, h=5, γ=0.995, and the v2.0i phase labels
with closed-opening cutoff 0.06. Eligible x rows were loss-mask-valid chunk
boundaries. A neighbor came from another demonstration and matched the phase,
object condition, and robot tolerances; up to eight were retained in nearest
EEF-position order. Targets were `h + C(y+h) + τ_V2(x→y) + 2.5` frames.
“Result Δ” is that target minus `h + C(x+h)`; negative is better for the
contrast route.

There were 14,601 eligible nodes overall: approach 4,474, grasp 2,517,
transport 3,372, insertion 4,238. The whole-dataset εₚ sweep was:

| εₚ | Nodes with ≥1 neighbor | Eligible nodes | Matched fraction | Pairs |
|---:|---:|---:|---:|---:|
| 0.5 cm | 324 | 14,601 | 2.22% | 432 |
| 1 cm | 1,292 | 14,601 | 8.85% | 2,341 |
| 2 cm | 3,142 | 14,601 | 21.52% | 7,847 |

No value reached 30%; the specified fallback selected εₚ=2 cm. The P1 training
array contains 7,847 pairs. Pair arrays are separate `int32 x_row`, `int32
y_row`, and `float32 target` files and are loaded by QC through memmaps; no
observation copies are stored. Pair content SHA256 is
`4093c62a462f38a20295cb88b0a656c42ede3cd3213ea5ca072c93c0c74217aa`.

### C0 phase results

“Matched” is matched x nodes / eligible phase nodes. Action distance is the
flattened five-step chunk L2 norm p50 / p90. `Grip differs` is the fraction of
pairs whose gripper command differs. Result Δ is p10 / p50 / p90 frames;
better/worse are fractions with result Δ ≤−5 / ≥+5 frames.

| εₚ | Phase | Matched | Pairs | Action L2 p50 / p90 | Grip differs | Result Δ p10 / p50 / p90 | Better / worse ≥5f |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5 cm | Approach | 31/4,474 (0.69%) | 34 | 0.542 / 1.311 | 0.0% | −20.50 / 6.14 / 46.54 | 26.5% / 55.9% |
| 0.5 cm | Grasp | 43/2,517 (1.71%) | 70 | 0.951 / 4.508 | 31.4% | −26.13 / 16.08 / 84.78 | 24.3% / 60.0% |
| 0.5 cm | Transport | 28/3,372 (0.83%) | 30 | 0.707 / 1.566 | 0.0% | −24.24 / 9.78 / 51.61 | 20.0% / 56.7% |
| 0.5 cm | Insertion | 222/4,238 (5.24%) | 298 | 0.593 / 2.141 | 15.4% | −12.22 / 11.48 / 36.21 | 13.8% / 71.5% |
| 1 cm | Approach | 184/4,474 (4.11%) | 263 | 0.548 / 1.255 | 4.6% | −57.49 / 10.64 / 72.29 | 28.1% / 60.8% |
| 1 cm | Grasp | 200/2,517 (7.95%) | 363 | 0.939 / 4.507 | 33.6% | −21.47 / 26.83 / 90.12 | 19.0% / 71.6% |
| 1 cm | Transport | 164/3,372 (4.86%) | 218 | 0.700 / 1.139 | 0.0% | −24.37 / 10.48 / 46.70 | 25.7% / 60.1% |
| 1 cm | Insertion | 744/4,238 (17.56%) | 1,497 | 0.616 / 2.137 | 14.4% | −10.57 / 11.44 / 35.28 | 14.2% / 70.9% |
| 2 cm | Approach | 725/4,474 (16.20%) | 1,612 | 0.627 / 1.628 | 7.3% | −53.32 / 11.25 / 79.05 | 26.6% / 61.2% |
| 2 cm | Grasp | 557/2,517 (22.13%) | 1,546 | 0.957 / 4.498 | 33.1% | −40.42 / 26.49 / 99.56 | 27.3% / 65.0% |
| 2 cm | Transport | 701/3,372 (20.79%) | 1,485 | 0.753 / 1.312 | 0.0% | −29.09 / 10.70 / 53.69 | 29.8% / 58.3% |
| 2 cm | Insertion | 1,159/4,238 (27.35%) | 3,204 | 0.643 / 2.158 | 14.2% | −12.67 / 11.82 / 39.40 | 14.9% / 71.1% |

### C0 grasp-boundary check

These rows use the selected εₚ=2 cm. Offset is the number of chunks before
the demonstration closing-start node. The fraction counts neighbor action
chunks containing a close command.

| Chunks before close | Matched nodes | Pairs | Neighbor chunks with close | Result Δ p10 / p50 / p90 frames |
|---:|---:|---:|---:|---:|
| 1 | 65 | 176 | 10.2% | −37.19 / 18.63 / 105.05 |
| 2 | 57 | 166 | 6.6% | −18.91 / 17.29 / 81.34 |
| 3 | 58 | 138 | 6.5% | −26.00 / 12.66 / 83.29 |

## P1 — contrast-trained Square graph critic

P1 used seed 0, 300k offline updates, batch 256, h=5, γ=0.995, two Q heads,
mean Q aggregation, layer normalization, α=100, learning rate `3e-4`,
best-of-32, and evaluation every 25k with 50 episodes. The critic minimized
the standard data regression loss plus an equally weighted mean over a
256-pair contrast minibatch. The actor used only standard data rows. Pair
weights/targets were row aligned and hash checked. The run directory is
`outputs/robomimic/square_mh/v20k/runs/P1/seed0/qc/v20k-square-qc-contrast-s0/square-mh-low_dim/sd00020261117_232354`.

### Learning curves and BC-candidate curves

Success values are in checkpoint order 25k through 300k. Last-four is the mean
over 225k–300k; AUC is trapezoidal and normalized over 25k–300k. “Max” includes
its first attaining step. The v2.0g comparison values are from its same 300k,
50-episode training-curve evaluations.

| Run | Policy success curve | Last 4 | Max @ step | AUC |
|---|---|---:|---:|---:|
| v2.0g QC TD | .00 / .00 / .00 / .00 / .00 / .00 / .00 / .02 / .00 / .10 / .12 / .14 | .090 | .14 @ 300k | .028182 |
| v2.0g graph V1 | .02 / .06 / .02 / .04 / .20 / .08 / .16 / .18 / .24 / .48 / .44 / .20 | .340 | .48 @ 250k | .182727 |
| v2.0k P1 graph | .00 / .02 / .06 / .08 / .20 / .26 / .22 / .06 / .36 / .28 / .28 / .26 | .295 | .36 @ 225k | .177273 |

| Actor BC candidates | BC success curve | Last 4 | Max @ step | AUC |
|---|---|---:|---:|---:|
| v2.0g QC TD actor | .02 / .14 / .02 / .10 / .32 / .34 / .32 / .60 / .50 / .46 / .44 / .44 | .460 | .60 @ 200k | .315455 |
| v2.0g graph V1 actor | .02 / .08 / .00 / .10 / .26 / .42 / .34 / .62 / .40 / .40 / .38 / .42 | .400 | .62 @ 200k | .292727 |
| v2.0k P1 actor | .04 / .04 / .02 / .20 / .30 / .44 / .40 / .32 / .50 / .68 / .38 / .50 | .515 | .68 @ 250k | .322727 |

At the three checkpoints with nested N evaluation, each entry below is
`nested best-of-N success − same-checkpoint eval_bc success`:

| Checkpoint | BC success | N=1 − BC | N=4 − BC | N=32 − BC |
|---:|---:|---:|---:|---:|
| 200k | 32% | 0 pp | +2 pp | −26 pp |
| 250k | 68% | −10 pp | −18 pp | −30 pp |
| 300k | 50% | −4 pp | −4 pp | −20 pp |

### Nested candidate-count sweep

Each checkpoint uses reset seeds 0–49 and nested prefixes from the same 32
proposal-noise batch at each decision. Length is successful-episode p50. Paired
`W/L` compares P1 with v2.0h graph V1 at the same checkpoint, N, and reset
seed: P1 succeeds / v2.0h fails versus the reverse; ties are omitted here.

| Checkpoint | N | v2.0h graph success; length p50 | P1 success; length p50 | Paired W/L |
|---:|---:|---:|---:|---:|
| 200k | 1 | 24/50 (48%); 231 | 16/50 (32%); 215.5 | 7 / 15 |
| 200k | 4 | 19/50 (38%); 163 | 17/50 (34%); 197 | 11 / 13 |
| 200k | 32 | 11/50 (22%); 182 | 3/50 (6%); 172 | 2 / 10 |
| 250k | 1 | 31/50 (62%); 251 | 29/50 (58%); 237 | 9 / 11 |
| 250k | 4 | 27/50 (54%); 168 | 25/50 (50%); 172 | 9 / 11 |
| 250k | 32 | 12/50 (24%); 150.5 | 19/50 (38%); 154 | 15 / 8 |
| 300k | 1 | 22/50 (44%); 188 | 23/50 (46%); 213 | 8 / 7 |
| 300k | 4 | 16/50 (32%); 162 | 23/50 (46%); 182 | 14 / 7 |
| 300k | 32 | 19/50 (38%); 159 | 15/50 (30%); 137 | 7 / 11 |

| P1 checkpoint | Best N | Best success | Difference from N=1 | Paired W/L vs N=1 |
|---:|---:|---:|---:|---:|
| 200k | 4 | 17/50 (34%) | +2 pp | 11 / 10 |
| 250k | 1 | 29/50 (58%) | 0 pp | — |
| 300k | 1 or 4 | 23/50 (46%) | 0 pp | N=4: 10 / 10 |

## A3 — early-close counterfactual at checkpoint 250k

At each state, only the gripper channel of the data chunk was replaced by the
calibrated closing command. “Better” means the critic score for that
counterfactual exceeded the data chunk score. The compared policies use the
v2.0j selection rules: graph `−max(softplus(Q heads))`; TD mean of the Q heads.
Candidate-close columns are the fraction of 32 BC proposals containing any
close command and the fraction of critic-selected proposals containing one.

| Critic | Chunks before close | States | Counterfactual better | Score delta p50 | BC candidates close | Selected candidate closes |
|---|---:|---:|---:|---:|---:|---:|
| v2.0j graph V1 | 1 | 299 | 63.5% | +1.546 | 40.0% | 74.2% |
| v2.0j graph V1 | 2 | 299 | 62.9% | +2.812 | 24.0% | 57.9% |
| v2.0j graph V1 | 3 | 299 | 64.9% | +3.560 | 13.1% | 38.8% |
| v2.0j TD | 1 | 299 | 94.0% | +1.522 | 40.0% | 92.0% |
| v2.0j TD | 2 | 299 | 91.3% | +1.534 | 24.1% | 78.9% |
| v2.0j TD | 3 | 299 | 91.6% | +1.590 | 13.1% | 53.5% |
| v2.0k P1 graph | 1 | 299 | 36.1% | −4.142 | 38.3% | 69.2% |
| v2.0k P1 graph | 2 | 299 | 36.5% | −7.782 | 22.8% | 47.2% |
| v2.0k P1 graph | 3 | 299 | 37.5% | −7.008 | 11.9% | 32.8% |

The graph-target difference between the first closing-action row and the
previous row was unchanged: 289 finite adjacent pairs, ΔC p10 / p50 / p90
`−1 / −1 / −1` frame.

## Artifacts and reproduction

- C0 and epsilon sweep: `outputs/robomimic/square_mh/v20k/c0.json`
- Pair manifest and memmapped arrays: `outputs/robomimic/square_mh/v20k/pairs/eps_0.020/`
- P1 run and learning curves: `outputs/robomimic/square_mh/v20k/runs/P1/seed0/`
- Nested N evaluations: `outputs/robomimic/square_mh/v20k/eval/p1_step_{200000,250000,300000}.json`
- P1 early-close check: `outputs/robomimic/square_mh/v20k/a3_p1.json`
- Caps and stage logs: `outputs/robomimic/square_mh/v20k/logs/`
- Reproduction commands: [RUN_v2.0k.md](RUN_v2.0k.md)

## push 명령

- QC (`graph-critic`) pending commits: `bdb8cc7 Add graph contrast pair critic training`; `2344dc3 Add graph-advantage BC weights for v2.0g`; `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits:
  - `b9ff075 Filter unreachable v2.0k contrast nodes`
  - `7b3a27a Implement v2.0k neighbor action contrasts`
  - `4d488b6 Correct v2.0j same-state grasp comparison`
  - `5f3c7af Keep only v2.0j A1 rollout summaries`
  - `b69fdd8 Compare v2.0j choices at shared reset states`
  - `255d52f Record v2.0j early-grasp analysis`
  - `8255ec6 Record v2.0j chunk close onset offsets`
  - `eb39849 Use bench interpreter for v2.0j stages`
  - `b173638 Add v2.0j early-grasp analysis`
  - `22a8c04 List v2.0i report commit for push`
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
  - This v2.0k report/runbook commit is current `HEAD`; its exact hash/title is printed by the command below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
