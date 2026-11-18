# Graph Critic v2.0l — Square graph-advantage actor and policy videos

Date: 2026-11-18  
Branch: `quasi_develop`; QC fork: `graph-critic`

## Decision summary

The Square graph-advantage weights were generated from the v2.0g V1 graph
costs and used for one 300k-step seed-0 run. The actor’s last-four evaluation
mean was 0.435, compared with 0.300 for best-of-32 policy selection. The
highest policy success among the final four checkpoints was 0.34 at 250k; that
checkpoint was used for the AWR videos. On the nested 50-seed sweep, AWR
reached 58% with N=4 at 250k and 48% with N=1 at 300k. The v2.0g video replay
matched v2.0i for seeds 5, 6, and 8. For seed 0, N=1 matched, while N=32 was
failure/400 frames in this replay versus success/139 frames in v2.0i.

## Commits, clean state, and checks

| Repository / stage | Revision | Start state |
|---|---|---|
| Root implementation | `9e83286` — `Implement v2.0l Square AWR and policy videos` | Clean |
| Root video invocation fix | `2401337` — `Fix v2.0l video evaluator invocation` | Clean |
| Root H.264 preset fix | `f48d969` — `Pass v2.0l H.264 preset to ffmpeg` | Clean |
| QC | `bdb8cc7` (`graph-critic`) | Clean; no v2.0l QC files changed |
| FQL | `e8cd16e` (detached, equal to `origin/master`) | Clean |
| DQC | `341c529` (`graph-critic`) | Clean |

Every canonical experiment process checked the root and all three submodule
worktrees and started with `git_dirty=false`. The AWR graph-advantage mode was
already implemented in QC. FQL and DQC were unchanged; the root submodule
pointer remained unchanged.

| Check | Result |
|---|---|
| Weight generation and metadata validation | Passed; 80,731 rows, content hash checked |
| QC row alignment / memmapped weight loading | Passed during the 300k training run |
| N-sweep evaluations | Passed; checkpoints 250k and 300k, 50 reset seeds each |
| Video generation | 8 complete H.264 files, each 512×256 at 20 fps |
| Pytest | Not run |
| RSS watchdog aborts in canonical stages | None |

Two initial video attempts exited before writing a valid movie: the first
called the evaluator with an incorrect argument shape, and the retry passed
the H.264 preset through an unsupported keyword. Both issues were corrected
and committed before the successful video reruns. Their logs remain in the
output tree.

## Memory policy and stage timing

Each stage ran in its own process and user systemd scope. Immediately before
launch, `MemoryMax=min(40% × MemAvailable, 12 GiB)` was recalculated. A
one-second recursive psutil watcher stopped a process above 80% of its cap and
wrote an abort JSON. `/usr/bin/time -v` measured each process, and
`XLA_PYTHON_CLIENT_PREALLOCATE=false` was set. The bench interpreter was used.
Video frames were streamed directly to imageio-ffmpeg/libx264 with preset
`veryfast`; no frame list was accumulated.

| Stage / attempt | MemoryMax | Wall time | Maximum RSS | Exit / note |
|---|---:|---:|---:|---|
| P0 weights and D2 | 4,742,814,105 B | 3.05 s | 223,412 KiB | 0 |
| P1 AWR training, 300k | 4,729,213,747 B | 2:00:41 | 2,569,608 KiB | 0 |
| N sweep, 250k | 4,753,973,248 B | 20:12.85 | 2,473,080 KiB | 0 |
| N sweep, 300k | 4,696,853,708 B | 20:34.21 | 2,468,660 KiB | 0 |
| v2.0g video, seed 5 initial attempt | 4,698,518,323 B | 4.06 s | 477,740 KiB | 1; invalid evaluator invocation |
| v2.0g video, seed 5 preset retry | 4,616,332,902 B | 14.12 s | 2,069,056 KiB | 1; unsupported preset keyword |
| v2.0g video, seed 5 final | 4,619,391,795 B | 48.37 s | 2,370,200 KiB | 0 |
| v2.0g video, seed 6 | 4,653,663,846 B | 48.38 s | 2,374,508 KiB | 0 |
| v2.0g video, seed 8 | 4,719,884,697 B | 51.39 s | 2,360,368 KiB | 0 |
| v2.0g video, seed 0 | 4,673,699,840 B | 43.31 s | 2,370,612 KiB | 0 |
| AWR video, seed 5 | 4,683,168,153 B | 43.32 s | 2,374,244 KiB | 0 |
| AWR video, seed 6 | 4,748,532,121 B | 52.36 s | 2,364,604 KiB | 0 |
| AWR video, seed 8 | 4,686,577,664 B | 43.31 s | 2,370,692 KiB | 0 |
| AWR video, seed 0 | 4,690,096,947 B | 51.37 s | 2,371,280 KiB | 0 |

## D2 — graph-advantage weights

For each valid QC chunk row, `A_t=C(s_t)−(c_t+C(s_{t+5}))` and
`w_t=exp(0.2 A_t)` were computed from the v2.0g Square V1 graph. Weights were
not normalized. Invalid rows were zero. The row-aligned float32 array was
loaded through a read-only memmap. Of 80,731 dataset rows, 78,320 were valid
for the advantage calculation; the target loss mask contains 76,770 rows.

| Skill | Valid rows | Row share | `A<0` | A p10 / p50 | Mean w | Weight-sum share |
|---|---:|---:|---:|---:|---:|---:|
| Better | 17,725 | 22.63% | 5.28% | 0 / 0 | 0.9737 | 23.35% |
| Okay | 25,650 | 32.75% | 13.02% | −1.2324 / 0 | 0.9372 | 32.53% |
| Worse | 34,945 | 44.62% | 12.32% | −1.7158 / 0 | 0.9329 | 44.12% |
| All | 78,320 | 100% | 10.96% | −0.6680 / 0 | — | 100% |

| v2.0i phase | Valid rows | `A<0` |
|---|---:|---:|
| Approach | 23,485 | 32.30% |
| Grasp | 12,847 | 7.65% |
| Transport | 17,149 | 0% |
| Insertion | 21,539 | 0% |

Thirty-three tiny positive roundoff values were clamped to zero to retain the
shortest-path invariant `A≤0`. The weight range was 0–1. Content hashes:
weight array `4e2e8b511406a28a03ae28d33d2dcd726eabcf32f65bcbd40cead47ab08be9d4`,
file SHA256 `da2e1c65520d2ea92ef876d90b65b13b1c18297b8d5e2afca6116909bba60ce5`,
QC observation order `7a4e9bc28294572776f24ab6cd749c167d2c65a76765abf8cf84a08a00da4d6c`,
and source full graph `94c51c56bbdff14d1bba970290cbada08d3b8c079e8837757ac48db3cb9976e0`.

## Performance comparison

Each curve lists evaluation success at 25k through 300k in 25k increments.
Last-four is the mean over 225k–300k. AUC is trapezoidal and normalized over
25k–300k. Max shows the earliest checkpoint attaining the maximum. BC is
best-of-32 candidate generation by the same actor without critic ranking.

| Policy run | Success curve | Last 4 | Max @ step | AUC | Training time |
|---|---|---:|---:|---:|---:|
| v2.0g QC TD | .00 / .00 / .00 / .00 / .00 / .00 / .00 / .02 / .00 / .10 / .12 / .14 | .090 | .14 @ 300k | .028182 | 2:54:10 |
| v2.0g graph V1 | .02 / .06 / .02 / .04 / .20 / .08 / .16 / .18 / .24 / .48 / .44 / .20 | .340 | .48 @ 250k | .182727 | 2:01:18 |
| v2.0k P1 graph | .00 / .02 / .06 / .08 / .20 / .26 / .22 / .06 / .36 / .28 / .28 / .26 | .295 | .36 @ 225k | .177273 | 2:03:58 |
| v2.0l AWR graph | .06 / .08 / .10 / .08 / .12 / .04 / .14 / .24 / .32 / .34 / .28 / .26 | .300 | .34 @ 250k | .172727 | 2:00:41 |

| BC candidate run | Success curve | Last 4 | Max @ step | AUC |
|---|---|---:|---:|---:|
| v2.0g QC TD actor | .02 / .14 / .02 / .10 / .32 / .34 / .32 / .60 / .50 / .46 / .44 / .44 | .460 | .60 @ 200k | .315455 |
| v2.0g graph V1 actor | .02 / .08 / .00 / .10 / .26 / .42 / .34 / .62 / .40 / .40 / .38 / .42 | .400 | .62 @ 200k | .292727 |
| v2.0k P1 actor | .04 / .04 / .02 / .20 / .30 / .44 / .40 / .32 / .50 / .68 / .38 / .50 | .515 | .68 @ 250k | .322727 |
| v2.0l AWR actor | .00 / .02 / .12 / .12 / .24 / .48 / .32 / .40 / .48 / .44 / .38 / .44 | .435 | .48 @ 150k | .292727 |

For the AWR checkpoints evaluated by the nested sweep, these are
`best-of-N success − same-checkpoint BC success`:

| Checkpoint | BC success | N=1 − BC | N=4 − BC | N=32 − BC |
|---:|---:|---:|---:|---:|
| 250k | 44% | +6 pp | +14 pp | −8 pp |
| 300k | 44% | +4 pp | +2 pp | −14 pp |

## Nested candidate-count sweep

The v2.0h graph V1 and v2.0l AWR evaluations use the same 50 reset seeds and
nested prefixes of one 32-proposal noise batch at each decision. Length is
successful-episode p50. Paired W/L counts are v2.0l success / v2.0h failure
versus the reverse at the same checkpoint, N, and reset seed; ties are omitted
from W/L.

| Checkpoint | N | v2.0h graph success; length p50 | v2.0l AWR success; length p50 | Paired W/L |
|---:|---:|---:|---:|---:|
| 250k | 1 | 31/50 (62%); 251 | 25/50 (50%); 223 | 7 / 13 |
| 250k | 4 | 27/50 (54%); 168 | 29/50 (58%); 185 | 12 / 10 |
| 250k | 32 | 12/50 (24%); 150.5 | 18/50 (36%); 145 | 14 / 8 |
| 300k | 1 | 22/50 (44%); 188 | 24/50 (48%); 225.5 | 9 / 7 |
| 300k | 4 | 16/50 (32%); 162 | 23/50 (46%); 177 | 16 / 9 |
| 300k | 32 | 19/50 (38%); 159 | 15/50 (30%); 128 | 7 / 11 |

At 250k AWR’s best N was 4 (58%, +8 pp versus its N=1 result); at 300k N=1
was highest at 48% (N=4 was 46%).

## Policy videos

Movies use two 256×256 agentview panels side by side (512×256 total), H.264,
20 fps. The v2.0g checkpoint is graph V1 250k. The AWR checkpoint is 250k,
the highest policy success checkpoint among 225k, 250k, 275k, and 300k.
N=1 and N=32 use the same nested proposal batch. “Success / length” gives
success and episode length in frames; a failed episode has the 400-frame cap.

| Reset seed | v2.0g N=1 | v2.0g N=32 | AWR N=1 | AWR N=32 | Match to v2.0i v2.0g replay |
|---:|---|---|---|---|---|
| 5 | success / 214 | failure / 400 | failure / 400 | success / 157 | Both outcomes and lengths match |
| 6 | success / 233 | failure / 400 | failure / 400 | failure / 400 | Both outcomes and lengths match |
| 8 | success / 324 | failure / 400 | success / 307 | success / 266 | Both outcomes and lengths match |
| 0 | success / 145 | failure / 400 | failure / 400 | failure / 400 | N=1 matches; N=32 differs (v2.0i: success / 139) |

The eight files are:

- `outputs/robomimic/square_mh/v20l/videos/v20g_graph_v1_250000_seed5.mp4`
- `outputs/robomimic/square_mh/v20l/videos/v20g_graph_v1_250000_seed6.mp4`
- `outputs/robomimic/square_mh/v20l/videos/v20g_graph_v1_250000_seed8.mp4`
- `outputs/robomimic/square_mh/v20l/videos/v20g_graph_v1_250000_seed0.mp4`
- `outputs/robomimic/square_mh/v20l/videos/v20l_graph_adv_250000_seed5.mp4`
- `outputs/robomimic/square_mh/v20l/videos/v20l_graph_adv_250000_seed6.mp4`
- `outputs/robomimic/square_mh/v20l/videos/v20l_graph_adv_250000_seed8.mp4`
- `outputs/robomimic/square_mh/v20l/videos/v20l_graph_adv_250000_seed0.mp4`

## Artifacts and reproduction

- Weights and D2: `outputs/robomimic/square_mh/v20l/weights/`
- AWR run and curves: `outputs/robomimic/square_mh/v20l/runs/AWR/seed0/`
- Nested sweeps: `outputs/robomimic/square_mh/v20l/eval/awr_step_{250000,300000}.json`
- Videos and per-video result JSON: `outputs/robomimic/square_mh/v20l/videos/`
- Caps and stage logs: `outputs/robomimic/square_mh/v20l/logs/`
- Commands: [RUN_v2.0l.md](RUN_v2.0l.md)

## push 명령

- QC (`graph-critic`) pending commits: `bdb8cc7 Add graph contrast pair critic training`; `2344dc3 Add graph-advantage BC weights for v2.0g`; `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits before this report commit:
  - `f48d969 Pass v2.0l H.264 preset to ffmpeg`
  - `2401337 Fix v2.0l video evaluator invocation`
  - `9e83286 Implement v2.0l Square AWR and policy videos`
  - `debedd6 Record v2.0k contrast-pair results`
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
  - This v2.0l report commit is current `HEAD`; its hash/title appears in the root command output below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
