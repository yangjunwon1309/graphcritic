Dataset: robomimic v0.1 MH low_dim, Can·Square (각 300 시연).

# Graph Critic v2.0g — graph-advantage BC and Square settling

Date: 2026-11-17  
Branch: `quasi_develop`; QC fork branch: `graph-critic`

## Decision summary

Can graph-advantage BC did not reach the specified BC-candidate threshold of
0.85: its last-four-evaluation mean was 0.815. Only 4.3–9.7% of rows per skill
had negative graph advantage, so the reweighting signal was sparse. The G0
control was close to the v2.0f V1 graph run in both last-four success (0.735
vs. 0.745) and AUC (0.660 vs. 0.647); this does not show a clear Can benefit
from cross-demonstration switching.

Square V1 passed G1 and V2 failed its pre-movement increase criterion, so V1
was selected. Square training completed for QC TD and QC graph V1. In the
fresh final-checkpoint evaluation, best-of-32 was below its same-checkpoint BC
candidate for both Square runs (TD 0.16 vs. 0.38; graph 0.18 vs. 0.52). The
training-curve last-four gaps were −0.37 and −0.06, respectively. These are
single seed results; the report's 50-episode comparison convention treats
differences within 0.05 as similar.

## Commits, clean state, and checks

| Item | Result |
|---|---|
| Root implementation commit | `c170078` — `Implement v2.0g weighted BC and Square settling` |
| QC implementation commit | `2344dc3` — `Add graph-advantage BC weights for v2.0g` |
| Root at experiment-stage starts | Clean, `quasi_develop`, `c170078` |
| QC at experiment-stage starts | Clean, `graph-critic`, `2344dc3` |
| FQL | Clean, detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master` |
| DQC | Clean, `graph-critic` at `341c52956ac445238cf95d71817451c4531efd7e` |
| Root tests | `tests/test_v20g.py` plus the v1.9 puzzle-hash regression: **6 passed**, one upstream AnyIO/pytest deprecation warning |
| QC tests | `tests/test_v20g_bc_weight.py`: **3 passed**, two upstream deprecation warnings |
| Static checks | `py_compile` / `compileall` and `git diff --check` passed |
| Submodule source changes | QC only; FQL and DQC unchanged |

Every experiment process checked all four repositories clean before launch.
The final-checkpoint replay stages repeated the clean-worktree check before
each process. Test attempts that failed during implementation were corrected
before the final passing test runs. One discarded Square graph invocation
used a lower-case variant name and exited before producing a graph; the
canonical V1 stage below completed successfully.

## Memory policy and stage timing

Stages ran sequentially, one process at a time, in a user systemd scope with
`MemoryMax=min(40% × MemAvailable, 12 GiB)`, a one-second psutil process-tree
watcher that terminates above 80% of the cap and writes an abort JSON, and
`/usr/bin/time -v`. `XLA_PYTHON_CLIENT_PREALLOCATE=false` was set. The
per-stage `MemoryMax` was recomputed before each process. No successful stage
triggered the RSS watcher.

| Stage | MemoryMax | Wall time | Maximum RSS | Exit / result |
|---|---:|---:|---:|---|
| P0 Can advantage weights and G0 target | 4,730,316,390 B | 3.05 s | 203,156 KiB | 0 |
| P1 Can graph + graph-advantage BC, 300k | 4,743,515,340 B | 1:10:14 | 2,542,452 KiB | 0 |
| P2 Can graph G0, 300k | 4,796,296,396 B | 1:10:57 | 2,526,492 KiB | 0 |
| Square S1 settling and movement scan | 4,801,716,224 B | 8.08 s | 1,276,528 KiB | 0 |
| Square V1 graph, targets, and D1 | 4,787,188,531 B | 2:03.85 | 2,358,656 KiB | 0 |
| Square V1 G1 | 4,812,341,248 B | 3:16.69 | 1,414,204 KiB | 0; pass |
| Square V2 graph, targets, and D1 | 4,802,419,097 B | 35.22 s | 1,415,636 KiB | 0 |
| Square V2 G1 | 4,817,038,540 B | 2:52.29 | 298,596 KiB | 2; gate failed |
| Square QC TD, 300k | 4,793,391,513 B | 2:54:10 | 2,590,132 KiB | 0 |
| Square QC graph V1, 300k | 4,790,368,665 B | 2:01:18 | 2,568,772 KiB | 0 |
| Fresh Can graph-adv checkpoint replay, policy and BC | 4,773,619,302 B | 4:39.69 | 2,346,248 KiB | 0 |
| Fresh Can G0 checkpoint replay, policy and BC | 4,792,739,430 B | 4:54.73 | 2,348,704 KiB | 0 |
| Fresh Square TD checkpoint replay, policy and BC | 4,792,452,710 B | 8:52.06 | 2,377,392 KiB | 0 |
| Fresh Square graph V1 checkpoint replay, policy and BC | 4,763,710,259 B | 8:26.88 | 2,370,928 KiB | 0 |

The discarded lower-case Square graph invocation took 1.04 s and peaked at
114,044 KiB. The P4 graph wrapper-path retry failed before the training
process (0.02 s, 10,860 KiB); the corrected command completed. These retries
did not overwrite canonical run artifacts.

## D2 — Can graph-advantage weights

For each valid chunk row, `A_t=C(s_t)−(c_t+C(s_{t+5}))` and
`w_t=exp(0.2 A_t)` were computed from the v2.0f Can V1 graph costs. The weights
were stored row-aligned as float32 and loaded by QC with a read-only memmap.
They were not normalized. Can had 62,756 dataset rows, 60,348 valid chunk
rows, and 59,183 target loss-mask rows.

| Skill | Valid rows | Row share | `A<0` fraction | A p10 / p50 | Mean w | Weight-sum share |
|---|---:|---:|---:|---:|---:|---:|
| Better | 13,461 | 22.31% | 4.31% | 0 / 0 | 0.9836 | 22.87% |
| Okay | 17,251 | 28.59% | 9.66% | 0 / 0 | 0.9522 | 28.38% |
| Worse | 29,636 | 49.11% | 8.57% | 0 / 0 | 0.9523 | 48.75% |

Overall A p10 / p50 were 0 / 0. Forty tiny positive roundoff values were
clamped to zero to preserve the shortest-path invariant `A≤0`. The weight
range was 0–1; a few very negative advantages underflowed to zero in float32.
The sparse negative-advantage rows explain why the weights stayed near one.

| Artifact | Value |
|---|---|
| Dataset ID | `robomimic:can-mh-low_dim:c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7` |
| QC observation-order content hash | `e680a5c478d74543ec5c383363399feebf37553ca2343066edec9a1e4cd8d42e` |
| Graph-advantage weight content SHA256 | `aeb8c1a0d9c5b97af8c1517763d22d9a62975b917cb0fcc2be663260be37820e` |
| G0 target | h=5, γ=0.995, 59,183 loss-mask rows, content hash `ea8962a6786bb6091db3f4f14721ac21669fda2cd17dc48d8fe89f19b7e04369` |
| G0 graph hash | `d9a6b16532d930debe96410077df611141d6f0f145c5b9393e544294cec23d34` |
| V1 graph hash | `4328398fb3bd2e592d46a1dbc9ea8eda373b9c774c074cb517947cd30b520222` |

By construction, G0 has `A=0` on every valid row and therefore `w=1`; its
weighted BC loss is identical to ordinary BC. The G0 target used the V1
valid/loss mask and fixed γ=0.995.

## Can performance — v2.0f reference and v2.0g

All training curves use 50 evaluation episodes every 25k steps. The final-four
mean is over 225k–300k; maximum reports the earliest step attaining the
maximum; thresholds use strict `success > threshold`. AUC is trapezoidal and
normalized over 25k–300k. “Fresh final” is a separate 50-episode, reset-seed-0
evaluation of `params_300000.pkl`; its result can differ from the 300k curve
point. Successful-length p50 is computed only over successful episodes in
that fresh evaluation. BC is best-of-32 candidate generation with the same
checkpoint actor but without critic ranking.

| Run / mode | Success at 25k / 50k / 75k / 100k / 125k / 150k / 175k / 200k / 225k / 250k / 275k / 300k | Last 4 mean | Max @ step | First >0.5 / >0.9 | AUC | Fresh final: success; length p50 | Training time |
|---|---|---:|---|---|---:|---|---:|
| v2.0f QC TD policy | .14 / .24 / .18 / .20 / .18 / .22 / .44 / .58 / .64 / .82 / .68 / .82 | .740 | .82 @ 250k | 200k / — | .423636 | 36/50 (.72); 108.5 | 2:03:17 |
| v2.0f TD actor BC | .60 / .46 / .80 / .84 / .86 / .88 / .84 / .84 / .78 / .74 / .72 / .72 | .740 | .88 @ 150k | 25k / — | .765455 | 37/50 (.74); 185 | Paired with TD |
| v2.0f QC graph V1 policy | .38 / .56 / .52 / .54 / .60 / .68 / .68 / .74 / .76 / .72 / .76 / .74 | .745 | .76 @ 225k | 50k / — | .647273 | 36/50 (.72); 117 | 1:11:27 |
| v2.0f graph actor BC | .60 / .50 / .84 / .84 / .96 / .88 / .82 / .84 / .74 / .78 / .80 / .66 | .745 | .96 @ 125k | 25k / 125k | .784545 | 37/50 (.74); 184 | Paired with graph |
| v2.0g graph-adv policy | .38 / .56 / .66 / .64 / .62 / .64 / .68 / .80 / .82 / .78 / .74 / .74 | .770 | .82 @ 225k | 50k / — | .681818 | 42/50 (.84); 118.5 | 1:10:14 |
| v2.0g graph-adv actor BC | .36 / .58 / .92 / .76 / .92 / .98 / .82 / .96 / .74 / .84 / .82 / .86 | .815 | .98 @ 150k | 50k / 75k | .813636 | 40/50 (.80); 170.5 | Paired with graph-adv |
| v2.0g G0 policy | .38 / .60 / .58 / .48 / .64 / .68 / .72 / .80 / .72 / .76 / .72 / .74 | .735 | .80 @ 200k | 50k / — | .660000 | 36/50 (.72); 112.5 | 1:10:57 |
| v2.0g G0 actor BC | .60 / .46 / .80 / .84 / .86 / .88 / .84 / .84 / .78 / .74 / .72 / .72 | .740 | .88 @ 150k | 25k / — | .765455 | 37/50 (.74); 185 | Paired with G0 |

The v2.0g graph-adv BC candidate last-four mean (0.815) is below the 0.85
decision threshold. It is 0.070 above the v2.0f graph-actor BC reference
(0.745), but this is one seed and not enough to establish a repeatable
improvement. The D2 negative-advantage coverage is low, supporting the
specified “advantage range is limited” interpretation rather than a broad
quality-reweighting result.

G0 and the v2.0f V1 graph are close: G0 policy last-four mean/AUC are
0.735/0.660, versus 0.745/0.647 for v2.0f V1. Both differences are within
the report's 0.05 success comparison tolerance; this experiment does not
isolate a clear cross-demonstration switching gain. For v2.0g, best-of-N minus
BC final-four success is −0.045 for graph-adv and −0.005 for G0. The first is
within the stated 0.05 comparison band, and the fresh graph-adv final replay
actually favored best-of-N by 0.04.

## Best-of-N minus BC at each checkpoint

Each sequence is `eval.csv success − eval_bc.csv success`, ordered 25k through
300k. Negative values mean critic ranking reduced success relative to the
same actor's BC candidates.

| Run | Per-checkpoint differences | Last-four mean |
|---|---|---:|
| Can v2.0f QC TD | −.46 / −.22 / −.62 / −.64 / −.68 / −.66 / −.40 / −.26 / −.14 / +.08 / −.04 / +.10 | .000 |
| Can v2.0f graph V1 | −.22 / +.06 / −.32 / −.30 / −.36 / −.20 / −.14 / −.10 / +.02 / −.06 / −.04 / +.08 | .000 |
| Can v2.0g graph-adv | +.02 / −.02 / −.26 / −.12 / −.30 / −.34 / −.14 / −.16 / +.08 / −.06 / −.08 / −.12 | −.045 |
| Can v2.0g G0 | −.22 / +.14 / −.22 / −.36 / −.22 / −.20 / −.12 / −.04 / −.06 / +.02 / .00 / +.02 | −.005 |
| Square v2.0g QC TD | −.02 / −.14 / −.02 / −.10 / −.32 / −.34 / −.32 / −.58 / −.50 / −.36 / −.32 / −.30 | −.370 |
| Square v2.0g graph V1 | .00 / −.02 / +.02 / −.06 / −.06 / −.34 / −.18 / −.44 / −.16 / +.08 / +.06 / −.22 | −.060 |

The Square results show a persistent selection gap: in the fresh checkpoint
replays, best-of-32 scored 8/50 versus BC 19/50 for TD and 9/50 versus 26/50
for graph V1. The Can fresh replays were closer: 42/50 vs. 40/50 for
graph-adv and 36/50 vs. 37/50 for G0.

## Square S1, D1, and G1

Square MH dataset ID was
`robomimic:square-mh-low_dim:da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d`
(SHA256 `da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d`);
all 80,731 QC-aligned transitions matched. Settling used the approved 3 mm
position-span / 3° orientation-span rule. All 300 demonstrations had a
settling frame at 5. First movement was the first later five-transition
displacement of at least 5 mm. Every demo had a detected first movement and
at least one pre-movement node.

| Skill | Demos | Settling frame p10 / p50 / p90 | First movement p10 / p50 / p90 | Pre-move nodes per demo p10 / p50 / p90 |
|---|---:|---|---|---|
| Better | 100 | 5 / 5 / 5 | 60 / 78 / 98 | 10 / 14 / 18 |
| Okay | 100 | 5 / 5 / 5 | 67.8 / 100 / 143 | 11 / 18 / 27 |
| Worse | 100 | 5 / 5 / 5 | 73.9 / 131.5 / 199.4 | 12.9 / 24 / 37 |

The scan covered 80,731 aligned QC rows; first movement was found in 300/300
demos. Square used 2 cm object-position cells, 15° yaw bins, up to 64
cross-demo candidates, Λ=10.5 frames, and τ capped at 80 frames. Gamma was
selected from the median first-pre-move-node C for each variant; both selected
γ=0.995.

| D1 metric | V1 dθ | V2 physical time |
|---|---:|---:|
| Source nodes / assigned | 5,723 / 2,974 (51.97%) | 5,723 / 4,598 (80.34%) |
| Nodes with lower C than G0 | 11,206 / 80,731 (13.88%) | 16,931 / 80,731 (20.97%) |
| C decrease p50 / p90 (frames) | 71.44 / 238.16 | 80.32 / 243.55 |
| Reset-start object-cell matches | 43 / 50 (86%) | 43 / 50 (86%) |
| Finite starts; C p10 / p50 / p90 | 43; 130.86 / 170.89 / 281.39 | 12; 151.84 / 205.92 / 237.18 |
| C_start / skill-demo median length: better / okay / worse | 0.988 / 0.660 / 0.529 | 1.190 / 0.795 / 0.638 |
| Recipient demos: better / okay / worse | 1,377 / 926 / 671 | 2,227 / 1,509 / 862 |
| Gamma source C p50; ideal γ; selected γ | 163.193; 0.993891; **0.995** | 159.012; 0.993731; **0.995** |
| Target content hash | `ad8b8d041744b9f64cd610f8956a35364884d43c736c0e07fa3f4bc77de9c297` | `4832bf3e5254db861706364ed5fd60ab7aa44e4f0cc0dc4d8ee94413e64d0b30` |
| G0 target content hash | `62540460cb22609a35f2697fcd015211ad9c9b9726663249aafff9e5383382e9` | `fe2d6a14704a2fef744e6bd4ae0c7ab6a3d8467901220e184577d35ce3b81c9f` |
| Full / held-out graph hashes | `94c51c56bbdff14d1bba970290cbada08d3b8c079e8837757ac48db3cb9976e0` / `a79eae6ef2e67c3ef72ec7138774386034e05f375e8e9882d0c9f82fef2eccd9` | `4cd15450b367e872a2c1259cc5333baa88e2d62258638a1a7ce5b6bc90ed0c5c` / `f92df4a814f1cb1c1a23218bb6f1fc58c4638b26499bd6b57a518597b9af29ca` |

V1 reused the v2.0f Square dθ checkpoint, trained for 20k steps. Its held-out
F3 chunk violation fraction was 0.5452 across 7,533 chunks (distance p50/p90
7.138 / 314.733; ε=1.25, threshold 6.25). V2 used pre-move transition p75
rates `v_ref=0.00509743 m/frame`, `ω_ref=0.0128415 rad/frame`, and gripper
opening `g_ref=0.0000829082/frame` over 30,018 transitions.

| G1 metric on 10 held-out better demos (320 sampled states) | V1 dθ | V2 physical time |
|---|---:|---:|
| Episode Spearman(C,t) p10 / p50 / p90 | −0.9780 / **−0.9294** / −0.6024 | −0.9627 / **−0.9198** / −0.6585 |
| Pre-move ΔC: n; mean / median; positive fraction | 57; −1.825 / −3.563; **21.05%** | 96; −2.619 / −1.741; **30.21%** |
| Moving ΔC: n; mean / median; positive fraction | 169; −7.953 / −4; 20.12% | 169; −7.953 / −4; 20.12% |
| First-movement ΔC p10 / p50 / p90 | −48.79 / −30.53 / −12.27 | −51.85 / −42.19 / −26.72 |
| Unmatched states | 78 / 320 (24.38%) | 42 / 320 (13.13%) |
| G1 | **Pass** | **Fail** |

Both variants passed the Spearman condition (median ≤−0.8). V1 also met the
pre-movement increase limit (≤25%); V2's 30.21% did not. V1 was therefore
selected for Square QC graph training.

## Square P4 performance

The configuration was seed 0, 300k offline updates, evaluation every 25k
using 50 episodes, batch 256, best-of-32, action chunks of 5, learning rate
`3e-4`, alpha 100, two Q-functions, layer normalization, mean Q aggregation,
and `sparse=false`. BC candidates were evaluated at every checkpoint using
the same actor. QC TD followed the robomimic QC setup; graph V1 used the
discounted h=5, γ=0.995 target.

| Run / mode | Success at 25k / 50k / 75k / 100k / 125k / 150k / 175k / 200k / 225k / 250k / 275k / 300k | Last 4 mean | Max @ step | First >0.5 / >0.9 | AUC | Fresh final: success; length p50 | Training time |
|---|---|---:|---|---|---:|---|---:|
| QC TD policy | .00 / .00 / .00 / .00 / .00 / .00 / .00 / .02 / .00 / .10 / .12 / .14 | .090 | .14 @ 300k | — / — | .028182 | 8/50 (.16); 205 | 2:54:10 |
| TD actor BC | .02 / .14 / .02 / .10 / .32 / .34 / .32 / .60 / .50 / .46 / .44 / .44 | .460 | .60 @ 200k | 200k / — | .315455 | 19/50 (.38); 229 | Paired with TD |
| QC graph V1 policy | .02 / .06 / .02 / .04 / .20 / .08 / .16 / .18 / .24 / .48 / .44 / .20 | .340 | .48 @ 250k | — / — | .182727 | 9/50 (.18); 153 | 2:01:18 |
| Graph V1 actor BC | .02 / .08 / .00 / .10 / .26 / .42 / .34 / .62 / .40 / .40 / .38 / .42 | .400 | .62 @ 200k | 200k / — | .292727 | 26/50 (.52); 236.5 | Paired with graph |

## Artifacts

- Can D2, weights, and G0 target: `outputs/robomimic/can_mh/v20g/weights/` and `outputs/robomimic/can_mh/v20g/graphs/g0/`
- Can training runs: `outputs/robomimic/can_mh/v20g/runs/QC_graph_adv/` and `outputs/robomimic/can_mh/v20g/runs/QC_graph_G0/`
- Square S1, graphs, D1, and G1: `outputs/robomimic/square_mh/v20g/s1_movement.json` and `outputs/robomimic/square_mh/v20g/graphs/{v1,v2}/`
- Square training runs: `outputs/robomimic/square_mh/v20g/runs/QC_td/` and `outputs/robomimic/square_mh/v20g/runs/QC_graph/`
- Fresh final-checkpoint episode results and resource logs: `outputs/robomimic/{can,square}_mh/v20g/logs/final_*.time.log`
- Commands: [RUN_v2.0g.md](RUN_v2.0g.md)

## push 명령

- QC (`graph-critic`) commits pending push: `2344dc3 Add graph-advantage BC weights for v2.0g`; `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) commits pending push:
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
  - This push-list update is current `HEAD`; its hash and title appear in the command output below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
