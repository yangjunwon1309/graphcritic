Dataset: OGBench cube-double-play 표준 데이터(100만), singletask task 1·2.

# Graph Critic v1.9 — object-factorized cube layout graph

Date: 2026-11-15  
Branch: `quasi_develop`; QC / DQC fork branches: `graph-critic`

## Commits, clean state, and checks

| Stage | Root execution commit | `git_dirty` at start |
|---|---|---|
| S1 primitive extraction | `aa766de` | `false` |
| S2 premeasure and task 1–2 layout searches | `2a4cc18` | `false` |
| S3 G2″ memory-safe retry | `43b32c1` | `false` |

| Stage | Elapsed time |
|---|---:|
| S1 primitive extraction | 5.32 s |
| S2 10% task 1 premeasure | 3.11 s |
| S2 task 1 full layout search | 28.30 s |
| S2 task 2 full layout search | 30.40 s |
| S3 first attempt, watchdog termination | 20.35 s |
| S3 memory-safe retry | 77.76 s |
| S4 combined graph / G4 | Not run (S3 gate failed) |
| S5 QC graph training | Not run (S3 gate failed) |

QC was clean at `f12e624ff62a23c77366e751832361fe8a017f79`; FQL was clean,
detached at `e8cd16eb490332924dfa2492097219f181765933`; DQC was clean at
`341c52956ac445238cf95d71817451c4531efd7e`. None of the submodules changed.

| Check | Result |
|---|---|
| `tests/test_v19.py tests/test_v18.py` after the S3 loader fix | **23 passed**, one upstream AnyIO/pytest deprecation warning (0.68 s) |
| `py_compile` for the replay audit and primitive loader | Passed |
| `git diff --check` | Passed |
| Puzzle graph hash regression | Covered by `tests/test_v19.py`; passed |

The replay-audit memory fix is `43b32c1` (`Bound v1.9 replay audit memory`).
The NPZ primitive members are now decompressed once, only the 200 sampled
primitive rows are wrapped, and each paired replay result is appended to JSONL
immediately.

## Memory policy and RAM record

The pre-S2 `free -g` record was 15 GiB total RAM and 11 GiB available. The cap
was `min(40% × MemAvailable, 12 GiB)`; 12 GiB was never the active limit.
Each S2/S3 process ran in a `systemd-run --user --scope` with `MemoryMax`, and
the Python process used the 5-second psutil watchdog that terminates above 80%
of that cap and writes a JSON abort record. Each stage was timed with
`/usr/bin/time -v`. The available-RAM sample changed slightly between stages,
so the exact calculated cap varied from 4.694 to 4.752 GiB.

| Stage / attempt | Cap | Maximum RSS | Time | Outcome |
|---|---:|---:|---:|---|
| Historical S2 attempt 1, pre compact search | Not capped | ≈9.5 GB | — | Stopped after dictionary-backed layout state growth |
| Historical S2 attempt 2, duplicate-entry heap | Not capped | 4.9 GB at early check; later ≈10.4 GB | — | Stopped; duplicate heap entries and repeated path-distance allocations grew RSS |
| S2 10% premeasure, task 1 | 4.717 GiB | 682,432 KiB (`/usr/bin/time`); search RSS 593,321,984 bytes | 3.11 s | Completed; estimate gate passed |
| S2 full task 1 | 4.752 GiB | 682,180 KiB | 28.30 s | Completed |
| S2 full task 2 | 4.709 GiB | 681,904 KiB | 30.40 s | Completed |
| S3 first attempt | 4.709 GiB | 4,806,840 KiB (`/usr/bin/time`); watchdog snapshot 4,922,511,360 bytes | 20.35 s | Watchdog sent SIGTERM above its 80% threshold; no G2 result |
| S3 memory-safe retry | 4.694 GiB | 774,692 KiB | 77.76 s | Completed; G2″ failed |

The premeasure used 1,045/10,452 primitives selected with seed 0. It had
3,587,136 states, max queue 103, and 779 goal-reachable layouts. Linear
extrapolation estimated full-search peak RSS at 716,249,418 bytes (0.667 GiB),
below the 70% cap threshold of 3,545,039,339 bytes; the gate passed. The sample
state count was close to the full count because the cell vocabulary also
includes release-event, goal, reset, and stack-support cells.

The first S3 run's `memory_abort_g2.json` records stage
`S3-G2-double-prime`, RSS 4.584 GiB, threshold 4,045,128,335 bytes, state
count 0, and queue size 0. The RSS jump came from repeated decompression of
the same full NPZ arrays inside the primitive-loading loop. No replay summary
was written by that attempt. After the loader fix, the retry stayed below
0.74 GiB and wrote one JSONL row per primitive.

## S1 — primitive extraction (D1)

| Metric | Value |
|---|---:|
| Dataset SHA256 | `a73d1a33d029cedb8bc170ef94791ec585fa2d9450096f4f2a02b8cfbcf608c9` |
| Episodes | 1,000 |
| Release events | 12,058 |
| Accepted one-cube primitives | 10,452 (cube 0: 5,222; cube 1: 5,230) |
| Discarded: both cubes moved | 271 |
| Discarded: neither cube moved | 1,088 |
| Discarded: ambiguous / failed single-move rule | 247 |
| Primitive duration p10 / p50 / p90 | 69 / 88 / 91 frames |
| Transport distance p50 | 0.20783 m |
| Both cubes move in the same five-frame window | 0.004150 (996,000 windows) |

## S2 — layout graph

Each task search used 10,452 primitives, an encoded state space of 3,625,072
states, one float32 cost vector, a no-duplicate indexed heap, and lazy edge
generation. The NPZ contains only `state_indices` and `C_layout`.

| Task | State count | Goal-reachable layouts | Max queue | Evaluated edges | Max RSS | Time | Gate |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 3,625,072 | 541,518 | 210,215 | 5,019,544 | 682,180 KiB | 28.30 s | Pass |
| 2 | 3,625,072 | 541,518 | 212,688 | 5,019,544 | 681,904 KiB | 30.40 s | Pass |

The premeasure's maximum queue was 103. Both full searches had a nonzero set
of layouts that can reach a task goal, satisfying S2.

## S3 — G2″ primitive transplantation replay

The fixed seed selected 100 primitives per cube. Same-context replay succeeded
for all 200; transplanted-context replay succeeded for 171/200. The pass rule
is transplanted success at least 90% of same-context success.

| Context | All | Cube 0 | Cube 1 |
|---|---:|---:|---:|
| Same context | 200/200 (1.000) | 100/100 (1.000) | 100/100 (1.000) |
| Transplanted context | 171/200 (0.855) | 85/100 (0.850) | 86/100 (0.860) |

| Transplanted failure type | Count |
|---|---:|
| Moved cube missed its recorded end position | 27 |
| Other cube moved by at least 1 cm | 2 |
| No safe transplant location | 0 |
| G2″ | **Fail** (`0.855 < 0.90 × 1.000`) |

The audit completed and returned exit status 2 for the failed gate. Results were
also appended per primitive to
`outputs/cube-double-play/v19/g2_replay_audit.rows.jsonl`.

## Initial v1.9 run — stop point

The initial workflow stopped after S3 because the original G2″ audit failed.
It was resumed in the v1.9b continuation below. The fixed 40k `dθ`
checkpoint and v1.8b graphs were not modified.

## Artifact paths

- Primitive artifact and D1 summary: `outputs/cube-double-play/v19/primitives/`
- 10% task 1 premeasure and extrapolation: `outputs/cube-double-play/v19/premeasure/task1_v4/`
- Task 1 and task 2 layout graphs: `outputs/cube-double-play/v19/layout/task1/`, `outputs/cube-double-play/v19/layout/task2/`
- G2″ summary and per-primitive JSONL: `outputs/cube-double-play/v19/g2_replay_audit.json`, `outputs/cube-double-play/v19/g2_replay_audit.rows.jsonl`
- Stage logs and caps: `outputs/cube-double-play/v19/logs/`, `outputs/cube-double-play/v19/memory_cap*.txt`
- Watchdog abort record: `outputs/cube-double-play/v19/memory_abort_g2.json`
- Run commands: [RUN_v1.9.md](RUN_v1.9.md)

## v1.9b continuation — transplant-path analysis and G4

Date: 2026-11-15. The continuation uses the same 40k `dθ` checkpoint and
v1.8b node graphs. It extends the transplant clearance path to include both
the moved cube path and the complete gripper XY path, including approach.
All processes ran sequentially in separate `systemd-run --user --scope`
scopes. No push was attempted.

| Item | Result |
|---|---|
| Corrected G4 matcher / runbook commit | `d138b1244f332c9d1b04592f48d2e9a6ebca93c2` |
| `git_dirty` at corrected G4 start | `false` for root, QC, FQL, and DQC |
| QC / FQL / DQC revisions | Unchanged; clean |
| Checks for this continuation | `py_compile experiments/v19_diagnostics.py`, `git diff --check`: passed; pytest not run |

### Failure analysis of the original 200 G2″ replays

The 29 failed and 171 successful transplant rows from the original audit were
compared. Endpoint error is the moved cube's final XYZ distance from its
recorded primitive endpoint. Path distances are the other cube's minimum XY
distance to the named path.

| Outcome | n | Endpoint error cm p10 / p50 / p90 / max | Other cube to moved-cube path cm p10 / p50 / p90 / max | Other cube to gripper XY path cm p10 / p50 / p90 / max |
|---|---:|---|---|---|
| Failed | 29 | 4.225 / 16.683 / 33.707 / 56.374 | 8.644 / 16.748 / 24.900 / 41.776 | 3.284 / 13.665 / 22.978 / 38.093 |
| Succeeded | 171 | 0.00048 / 0.0141 / 0.652 / 3.810 | 7.741 / 15.778 / 34.283 / 52.148 | 5.452 / 11.888 / 25.844 / 45.155 |

| Contact diagnostic | Failed | Succeeded |
|---|---:|---:|
| Contact broke before final action | 10/29 (34.48%) | 8/171 (4.68%) |
| First contact-drop step p10 / p50 / p90 (traces with any drop) | 47.4 / 52 / 91.4 (n=13) | 69 / 88 / 91 (n=170) |

Failure types were 27 moved-cube endpoint misses and 2 cases where the other
cube moved; there were no cases without a safe transplant location.

### Expanded-path G2″ radius audit

Each radius used the same seed-1 sample of 100 primitives per cube. Same-context
replay was 200/200 for all three radii.

| Clearance radius | Same-context success, cube 0 / 1 / all | Transplanted success, cube 0 / 1 / all | Transplant / same ratio | No safe location | Gate |
|---:|---|---|---:|---:|---|
| 6 cm | 100/100 / 100/100 / 200/200 | 90/100 / 85/100 / 175/200 | 0.875 | 0 | Fail |
| 8 cm | 100/100 / 100/100 / 200/200 | 90/100 / 85/100 / 175/200 | 0.875 | 0 | Fail |
| 10 cm | 100/100 / 100/100 / 200/200 | 90/100 / 85/100 / 175/200 | 0.875 | 0 | Fail |

No radius reached the required 0.90 ratio, so the prescribed fallback was
selected: 6 cm, with G2″ treated as report-only. The S2 rebuild therefore used
the expanded cube-path ∪ gripper-path noninterference rule at 6 cm.

### Recomputed S2 layout graphs

The 10% task-1 premeasure selected 1,045 of 10,452 primitives and had 3,587,136
states, maximum queue 103, and 779 reachable layouts. The full search projected
3,625,072 states. Estimated peak RSS was 870,956,042 bytes (0.811 GiB), below
the 70% cap threshold of 3,441,991,024 bytes; the premeasure gate passed.

| Task | States | Goal layouts | Goal-reachable layouts | Max queue | Evaluated edges | `/usr/bin/time -v` max RSS | Wall time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,625,072 | 49 | 520,974 | 203,698 | 4,940,023 | 723,096 KiB | 32.07 s |
| 2 | 3,625,072 | 30 | 520,973 | 204,447 | 4,940,003 | 723,200 KiB | 31.00 s |

The layout artifacts contain only `state_indices` and `C_layout`; the expanded
clearance path is recorded as `cube_union_effector_xy`. New artifacts are under
`outputs/cube-double-play/v19/layout_r6cm/`; the initial layout outputs remain
unchanged.

### S4 combined graphs and corrected G4 gate

The combined graph builds used `layout_r6cm`, the unchanged v1.8b task graphs,
and `B*=6`. The first G4 diagnostic required an exact full layout tuple and
returned zero matches; that matcher did not follow the specification's
upper-layer XY-cell match and was preserved as
`g4_diagnostics_pre_cell_match.json`. Commit `d138b12` corrected the matcher to
filter by the pair of upper-layer XY cells, then select the nearest normalized
robot window. The corrected diagnostic is the gate result below.

| Task | Combined graph hash | Accepted / retained bridges | Graph reachable fraction | Node reachable fraction | Match | Unmatched | Unreachable / all starts | Start C p10 / p50 / p90 | TD successes / 50 | TD success steps p10 / p50 / p90 | C p50 / TD p50 |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| 1 | `f3c1c714fac663c97bf70fe44f0a4e3a189fcbc7d09df421bd2dbe2a4156f811` | 519,769 / 33,691 | 0.874519 | 0.871973 | 39/50 (0.78) | 11/50 | 0/50 (0.00) | 159.907 / 474 / 474 | 37 | 58.6 / 64 / 210.6 | 7.406 |
| 2 | `8302549337206857782bbd4209180415d9aa3d8b55ea33e8c35f25c339bac247` | 519,769 / 34,932 | 0.875829 | 0.873260 | 27/50 (0.54) | 23/50 | 0/50 (0.00) | 714.885 / 714.885 / 714.885 | 19 | 128.4 / 140 / 377.8 | 5.106 |

| G4 gate | Required | Result |
|---|---:|---:|
| Task 1 and task 2 start match rate | ≥0.90 each | 0.78 / 0.54 — Fail |
| Unreachable starts | ≤0.05 each | 0.00 / 0.00 — Pass |
| Task 1 C p50 / TD success-step p50 | ≤3 | 7.406 — Fail |
| Overall G4 | All above | **Fail** |

The selected discount was γ=0.999 for both tasks. The G4 script wrote target
artifacts before reporting its failed gate:

| Task | Valid / loss mask | Capped loss-mask fraction | Target mean / p50 / p90 / max | Target content hash |
|---:|---:|---:|---|---|
| 1 | 0.996 / 0.996 | 0.126100 | 513.436 / 458.242 / 1,000 / 1,000 | `8ea5b8c303feda87b15ee44f2ff03a482261245a0f9be615c95af4b16ddb1522` |
| 2 | 0.996 / 0.996 | 0.124739 | 504.068 / 448.964 / 1,000 / 1,000 | `88070f713f7407f114fae0383419044b4a1d85594681f1f82527708d5a179719` |

### Memory and elapsed time for the continuation

At the corrected G4 start, `free -g` showed 15 GiB total and 11 GiB available.
The computed hard cap was 4,940,434,636 bytes (4.60 GiB); all other continuation
stages also used a per-process cap computed as `min(40% × MemAvailable, 12 GiB)`.

| Stage | Cap range / value | `/usr/bin/time -v` maximum RSS | Elapsed |
|---|---:|---:|---:|
| Historical failure analysis | 4.63 GiB | 919,996 KiB | 39.72 s |
| r=6 cm audit | 4.63 GiB | 919,328 KiB | 75.85 s |
| r=8 cm audit | 4.62 GiB | 919,792 KiB | 75.36 s |
| r=10 cm audit | 4.63 GiB | 919,304 KiB | 76.10 s |
| S2 premeasure | 4.62 GiB | 723,524 KiB | 3.99 s |
| S2 memory estimate | 4.58 GiB | 15,676 KiB | 0.05 s |
| S2 full task 1 | 4.62 GiB | 723,096 KiB | 32.07 s |
| S2 full task 2 | 4.63 GiB | 723,200 KiB | 31.00 s |
| S4 combined graph task 1 | 4.63 GiB | 1,345,696 KiB | 7.86 s |
| S4 combined graph task 2 | 4.62 GiB | 1,344,256 KiB | 7.55 s |
| Corrected G4 | 4,940,434,636 B | 4,114,540 KiB | 91.89 s |

The corrected G4 process completed with exit status 2 for the failed gate and
did not write an RSS-abort JSON. Its `/usr/bin/time` peak was 4,213,288,960
bytes (3.924 GiB), above the RSSWatch 80%-of-cap threshold of 3,952,347,709
bytes (3.68 GiB), but below the systemd `MemoryMax` of 4,940,434,636 bytes.
The 5-second process RSS watcher did not record/terminate at that peak. There
were no memory-triggered stage stops in this continuation. The prior S3
watchdog stop and its JSON record remain documented in the initial memory
table above.

## Continuation stop point

The workflow stopped at G4: task 1/task 2 match rates were 0.78/0.54 and the
task-1 C-to-TD median ratio was 7.406, failing the required limits. S5 QC graph
training for task 1 and task 2 was not started. No v1.9 QC performance values
are available.

## v1.9c continuation — stationary potentials and direct layout starts

The continuation reused the fixed robot-only dθ checkpoint at
`outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000/`, the
v1.8b node graphs, the v1.9 primitives, and the `layout_r6cm` task layouts.
No earlier artifact was overwritten. QC was not run because the revised G4
cost-ratio gate failed.

### Commits, clean state, and checks

| Stage | Root commit | Root `git_dirty` | QC / FQL / DQC state |
|---|---|---|---|
| Task 1–2 graph builds and direct-start G4 | `58d2448` | `false` | Clean; unchanged |
| Corrected G2″ 1 mm control | `1af45f4` | `false` | Clean; unchanged |
| Target reload validation | `1af45f4` | `false` | Clean; unchanged |

`py_compile` passed for the v1.9c scripts and memory-watch changes;
`git diff --check` passed. Pytest was not run. Both targets loaded through
`graphcritic.io.load_targets` with the expected task dataset IDs, graph hashes,
discounted kind, h=5, and explicit loss masks.

At the first stage, `free -g` reported 15 GiB total and 11 GiB available.
The calculated `MemoryMax` was 4,967,338,803 bytes (4.626 GiB); the corrected
G2″ rerun used 4,956,617,113 bytes (4.616 GiB). RSS polling was set to one
second. No RSS watchdog abort JSON was written.

| Stage | Elapsed wall time | `/usr/bin/time -v` max RSS | Result |
|---|---:|---:|---|
| Task 1 combined graph and provisional target | 12.91 s | 1,361,272 KiB | Completed |
| Task 2 combined graph and provisional target | 13.05 s | 1,358,524 KiB | Completed |
| Direct starts, historical node-match comparison, and target rewrite | 9.41 s | 2,183,668 KiB | Completed; G4 failed |
| G2″ 1 mm control, corrected report definition | 39.19 s | 774,972 KiB | Completed |
| Target reload validation | 0.38 s | 95,176 KiB | Passed |
| QC graph training | Not run | — | Stopped by G4 |

### Potential seeding and combined graphs

The layout penalty was 10.5 steps. “Placement event” counts retain the prior
release-boundary seed convention; stationary nodes use their own observed
layout. Stationary means the entire trailing five-frame window has zero
contact, each cube stays within 1 cm of its first window position, and both
cubes are table-supported or stacked throughout.

| Task | Placement event nodes with finite potential | Noncontact stationary candidates | Stationary nodes with finite potential | Unique potential nodes | Accepted / retained bridges | Graph reachability |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,938 | 102,789 | 84,188 | 86,126 | 519,769 / 33,691 | 0.987036 |
| 2 | 1,938 | 102,789 | 84,188 | 86,126 | 519,769 / 34,932 | 0.987127 |

| Task | Graph hash | Node route ending at data / bridge / upper-layer layout |
|---:|---|---|
| 1 | `1d16c35329ee3397ba2d0b7cdc726bd1c462facf20a46b3065ffdaaa65029048` | 0.004930 / 0.059395 / 0.935674 |
| 2 | `f9729c1028834e18a37dc6c64090e0cdbc4149533a4dbe14cf78e9763ce4bc47` | 0.007365 / 0.064235 / 0.928400 |

### Direct start-layout costs and G4

Direct `C_start` is `C_layout + 10.5`. TD success-step reference medians are
64 frames for task 1 and 140 for task 2. The old node-match comparison uses
the v1.9b combined graph and the existing cell-pair then nearest-robot-window
matcher.

| Task | Direct starts reachable | Unreachable | Out of vocabulary | Direct `C_start` p10 / p50 / p90 | `C_start` p50 / TD median | γ |
|---:|---:|---:|---:|---|---:|---:|
| 1 | 50/50 | 0/50 | 0/50 | 308.0 / 362.5 / 404.5 | 5.664× | 0.999 |
| 2 | 50/50 | 0/50 | 0/50 | 482.0 / 482.0 / 483.0 | 3.443× | 0.999 |

| Task | Old node-match rate | Old matched-node C p10 / p50 / p90 | Distinct matched graph nodes |
|---:|---:|---|---:|
| 1 | 39/50 (0.78) | 159.907 / 474.000 / 474.000 | 2 |
| 2 | 27/50 (0.54) | 714.885 / 714.885 / 714.885 | 1 |

| G4 gate | Required | Result |
|---|---:|---|
| Unreachable + out-of-vocabulary starts, each task | ≤0.05 | Task 1: 0.00; task 2: 0.00 — Pass |
| Task 1 direct `C_start` p50 / TD success-step p50 | ≤3.0 | 362.5 / 64 = 5.664 — Fail |
| Overall G4 | Both conditions | **Fail** |

### G2″ — 1 mm context control

The audit reused the v1.9b seed-1 sample (100 primitives per cube) and the
saved same-context and r=6 cm rows. Same-context success follows the original
endpoint-only criterion; altered-context success also requires the other cube
to move less than 1 cm. Endpoint errors are in centimeters.

| Context | Success | Early contact break | Endpoint error p10 / p50 / p90 / max | Other cube stayed within 1 cm |
|---|---:|---:|---|---:|
| Same context | 200/200 (1.000) | 3/200 (0.015) | 0.000337 / 0.005238 / 0.056813 / 3.911 | 199/200 (0.995) |
| Other cube shifted 1 mm | 197/200 (0.985) | 8/200 (0.040) | 0.000580 / 0.009353 / 0.112367 / 15.286 | 199/200 (0.995) |
| Transplant at r=6 cm | 175/200 (0.875) | 17/200 (0.085) | 0.000454 / 0.018906 / 9.842092 / 47.858 | 200/200 (1.000) |

Transplant success / 1 mm control success: `175/197 = 0.888325`.

### h=5 discounted targets

Both tasks selected γ=0.999 from their direct `C_start` p50 using the closest
value in `{0.99, 0.995, 0.999}` to `exp(-1/C_start,p50)`. Target statistics are
over loss-mask rows. Normalized quantiles are for `y × (1−γ)`.

| Task | Valid / loss mask | Capped loss-mask fraction | y mean / p50 / p90 / max | `(1−γ)y` p10 / p50 / p90 | Graph hash | Target hash |
|---:|---:|---:|---|---|---|---|
| 1 | 0.996 / 0.996 | 0.013029 | 355.450 / 351.256 / 417.701 / 1,000 | 0.270326 / 0.351256 / 0.417701 | `1d16c353…65029048` | `d7aa4ebd…cb2aecc` |
| 2 | 0.996 / 0.996 | 0.012938 | 350.161 / 345.715 / 411.257 / 1,000 | 0.268499 / 0.345715 / 0.411257 | `f9729c10…3ce4bc47` | `9fcd26e3…dc99af42` |

### Training stop point

G4 failed the task 1 direct-cost ratio at 5.664×. QC graph runs for task 1 and
task 2 were not started. No v1.9c policy success curves, threshold steps, or
AUC were produced.

| Comparison | Task 1 final success | Task 2 final success |
|---|---:|---:|
| QC TD, v1.8b | 0.755 | 0.405 |
| QC graph, v1.8b | 0.145 | 0.000 |
| QC graph γ=0.999, v1.8c | 0.045 | Not run |
| QC graph, v1.9c | Not run (G4 fail) | Not run (G4 fail) |

Artifacts: `outputs/cube-double-play/v19/v19c/` (graphs, targets, direct-start
diagnostics, G2″ 1 mm rows, memory records, and timing logs). Commands are in
[RUN_v1.9.md](RUN_v1.9.md).

## v1.9d continuation — height-aware non-interference and QC graph runs

The v1.9d work reused the fixed 40k robot-only `dθ` model, v1.8b node graphs,
v1.9 primitives, and the v1.9c stationary-layout potential and direct-start
method. New artifacts are under `outputs/cube-double-play/v19/v19d/`.

### Commits, clean state, and checks

| Item | Result |
|---|---|
| Root execution commit | `aba8734e032d5b9060c147dc9624219efa2f0e7c` (`quasi_develop`) |
| Root implementation commits | `71dc663` height-aware paths; `446501d` bitset cleanup; `fa58297` route cell lookup; `12ee9fb` route start/goal layouts; `aba8734` target row validation |
| `git_dirty` before every v1.9d stage and both QC runs | `false` |
| QC / FQL / DQC | Clean and unchanged; QC `f12e624ff62a23c77366e751832361fe8a017f79`, FQL detached at `e8cd16eb490332924dfa2492097219f181765933`, DQC `341c52956ac445238cf95d71817451c4531efd7e` |
| Tests | Pytest not run; `py_compile` and `git diff --check` passed |
| Target verification | Both targets loaded and matched expected task dataset IDs, graph hashes, `h=5`, gamma, and 1,000,000 rows |
| Process policy | One stage at a time, `systemd-run --user --scope`, 1-second RSS watch, and `/usr/bin/time -v` |

The pre-run `free -g` record was 15 GiB total and 11 GiB available
(`MemAvailable=12,112,320 KiB`). `MemoryMax` was 4,961,206,272 bytes
(4.62 GiB), equal to 40% of available RAM. No stage wrote a memory-abort
record. The first task-1 layout attempt stopped on a cleanup-variable bug
(16.59 s, max RSS 725,196 KiB); the fix was committed before the successful
task-1 rerun.

| Stage | Elapsed wall time | Maximum RSS | Exit |
|---|---:|---:|---:|
| G2″ height-aware audit | 74.81 s | 920,972 KiB | 0 |
| S2′ layout task 1 | 39.04 s | 724,880 KiB | 0 |
| S2′ layout task 2 | 39.31 s | 725,128 KiB | 0 |
| Combined graph/target task 1 | 13.28 s | 1,360,276 KiB | 0 |
| Combined graph/target task 2 | 13.40 s | 1,358,896 KiB | 0 |
| Direct starts, G4, provisional target selection | 9.96 s | 2,183,668 KiB | 0 |
| Target reload validation | 0.47 s | 105,352 KiB | 0 |
| Task-1 shortest-route diagnostic | 2.49 s | 818,896 KiB | 0 |
| QC graph task 1, 300k | 25:41.14 | 2,965,652 KiB | 0 |
| QC graph task 2, 300k | 25:18.46 | 2,891,148 KiB | 0 |

### Height-aware blocked paths and G2″ audit

The low-frame rule was: the moved cube bottom is less than 2 cm above the
other cube's top, or the effector is less than 4 cm above the other cube's
top. Only the moved-cube and effector XY paths in low frames contribute to
the 6 cm blocked-cell mask. High carry frames are excluded.

| Blocked cells per primitive | Existing full XY path p50 / p90 | Height-aware low path p50 / p90 |
|---|---:|---:|
| Task 1 layout | 144 / 209 | 111 / 170 |
| Task 2 layout | 144 / 209 | 111 / 170 |

| Context | Success | Early contact break | Endpoint error cm p10 / p50 / p90 / max |
|---|---:|---:|---|
| Same context | 200/200 (1.000) | 3/200 (0.015) | 0.000337 / 0.005238 / 0.056813 / 3.911 |
| Other cube shifted 1 mm | 197/200 (0.985) | 8/200 (0.040) | 0.000580 / 0.009353 / 0.112367 / 15.286 |
| Transplant, prior full XY rule | 175/200 (0.875) | 17/200 (0.085) | 0.000454 / 0.018906 / 9.842 / 47.858 |
| Transplant, height-aware rule | 177/200 (0.885) | 13/200 (0.065) | 0.000332 / 0.013439 / 10.671 / 47.858 |
| Height-aware, other cube under high carry path | 170/193 (0.8808) | 12/193 (0.0622) | 0.000408 / 0.013181 / 11.475 / 47.858 |

Height-aware transplant success divided by the 1 mm control success was
`177/197 = 0.898477`. Seven sampled cases had no available placement with the
other cube under the high carry path. G2″ is reported for this experiment; it
did not gate graph construction or training.

### S2′ — layout graphs

Both searches used 10,452 primitives and an encoded state space of 3,625,072.

| Task | Goal layouts | Goal-reachable layouts | Max queue | Evaluated edges | Graph-search max RSS | Time |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 49 | 542,381 | 209,497 | 4,999,171 | 597,553,152 B | 39.04 s |
| 2 | 30 | 542,379 | 213,784 | 4,999,150 | 597,204,992 B | 39.31 s |

### Combined graphs and direct-start G4

Each graph used `B*=6`, `Λ_T=10.5`, all accepted bridges, and potentials on
release-event plus eligible non-contact stationary nodes. A stationary node
has no contact during the full trailing five-frame window, both cubes move
less than 1 cm within that window, and both support classes are table or
stacked.

| Task | Graph hash | Accepted / retained bridges | Graph reachability | Potential nodes: placement / stationary / unique | Route ending at data / bridge / layout |
|---:|---|---:|---:|---|---|
| 1 | `7830c01290dddef88be8aed99a20a29088d28472fce4d79b2179810975392990` | 519,769 / 33,691 | 0.987387 | 1,950 / 84,547 / 86,497 | 0.483% / 5.229% / 94.288% |
| 2 | `22ac49021cde082ee1251e342707cbba9f2504ff9c2b2dcf2732e3c504188bfa` | 519,769 / 34,932 | 0.987478 | 1,950 / 84,547 / 86,497 | 0.736% / 6.039% / 93.225% |

| Task | Start reachable | Unreachable / OOV | `C_start` p10 / p50 / p90 | p50 / TD success median | γ | Prior node-match rate / distinct nodes / matched C p50 |
|---:|---:|---:|---|---:|---:|---|
| 1 | 50/50 | 0 / 0 | 162.5 / 162.5 / 288.0 | 2.539× (TD p50 64) | 0.995 | 39/50 (0.78) / 2 / 474.0 |
| 2 | 50/50 | 0 / 0 | 482.0 / 482.0 / 483.0 | 3.443× (TD p50 140) | 0.999 | 27/50 (0.54) / 1 / 714.885 |

The v1.9d G4 report values passed: unreachable plus out-of-vocabulary starts
were 0 for both tasks, and task-1 `C_start` p50 / TD success-step p50 was
`162.5/64 = 2.539`, within the limit of 3. The user specified G4 as
report-only for this revision; both training runs were executed regardless.

Task-1 start layout was `[[21,0,0],[21,-5,0]]`. Its shortest layout route
reached `[[21,0,0],[22,6,0]]` in two primitives. The first primitive moved
cube 1; both route primitives moved cube 1. The route did not first clear
cube 0.

### h=5 discounted targets

Target statistics are over loss-mask rows. Normalized quantiles are
`y × (1−γ)`; capped fraction is `source == 2` among loss-mask rows.

| Task | γ | Valid / loss mask | Capped | y mean / p50 / p90 / max | `(1−γ)y` p10 / p50 / p90 | Data / bridge / layout route nodes | Target SHA256 |
|---:|---:|---:|---|---|---|---|---|
| 1 | 0.995 | 0.996 / 0.996 | 0.012677 | 172.949 / 175.515 / 185.893 / 200 | 0.789633 / 0.877575 / 0.929464 | 0.483% / 5.229% / 94.288% | `33dc2ed7d5a5f15480efbde4e497cdf6923d7d0162e7a2d0fad082287a2d4dc3` |
| 2 | 0.999 | 0.996 / 0.996 | 0.012585 | 346.294 / 341.446 / 407.415 / 1,000 | 0.267400 / 0.341446 / 0.407415 | 0.736% / 6.039% / 93.225% | `bd9fb61fd90912ab4b3f0cdfd2f665cdbd833d16e954e8efd75dd24bbfe66f83` |

### QC graph results

Each evaluation used 50 episodes. Final success is the mean of the last four
evaluations (225k–300k); AUC is trapezoidal area normalized over 25k–300k;
threshold steps use strict `success > threshold`.

| Task | Success 25k / 50k / 75k / 100k / 125k / 150k / 175k / 200k / 225k / 250k / 275k / 300k | Last 4 mean | First >0.5 / >0.9 | AUC | Critic loss / target Spearman | Training wall time |
|---:|---|---:|---|---:|---|---:|
| 1 | 0.00 / 0.00 / 0.00 / 0.02 / 0.06 / 0.04 / 0.08 / 0.14 / 0.08 / 0.12 / 0.04 / 0.12 | 0.090 | — / — | 0.05818 | 0.804500 / 0.997127 | 25:41.14 |
| 2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.04 | 0.010 | — / — | 0.00182 | 49.078650 / 0.988210 | 25:18.46 |

| Reference | Task 1 final success | Task 2 final success |
|---|---:|---:|
| QC TD, v1.8b | 0.755 | 0.405 |
| QC graph, v1.8b | 0.145 | 0.000 |
| QC graph γ=0.999, v1.8c | 0.045 | Not run |
| QC graph, v1.9d | 0.090 | 0.010 |

Run directories:

- Task 1: `outputs/cube-double-play/v19/v19d/runs/QC_graph/task1/seed0/qc/v19d-cube-t1-qc-graph-s0/cube-double-play-singletask-task1-v0/sd00020261115_123356/`
- Task 2: `outputs/cube-double-play/v19/v19d/runs/QC_graph/task2/seed0/qc/v19d-cube-t2-qc-graph-s0/cube-double-play-singletask-task2-v0/sd00020261115_130006/`

Other v1.9d artifacts: `g2_height_aware.json`, `layout/task{1,2}/`,
`graphs/task{1,2}/`, `g4_direct_starts.json`, `task1_start_route.json`,
`target_validation.json`, `logs/`, and `memory_cap.txt` under
`outputs/cube-double-play/v19/v19d/`. Commands are in [RUN_v1.9.md](RUN_v1.9.md).


## v1.9e continuation — robot-conditioned stationary potentials

This continuation reused the fixed dθ checkpoint at
outputs/cube-double-play/v18/dtheta_robot_window5_r40k/step_040000, the
v1.8b node graphs, v19 primitives, and v1.9d layout graphs. New outputs are
under outputs/cube-double-play/v19/v19e/. The v1.9d artifacts were not
overwritten.

### Commits, clean state, and checks

| Item | Result |
|---|---|
| Root implementation and runbook commit | 18c21ef0d4f14667928aabe5ad8968385d4a6ccc |
| Root execution commit for all v1.9e stages | 18c21ef0d4f14667928aabe5ad8968385d4a6ccc |
| QC execution commit | f12e624ff62a23c77366e751832361fe8a017f79 |
| FQL execution revision | e8cd16eb490332924dfa2492097219f181765933 (detached) |
| DQC execution commit | 341c52956ac445238cf95d71817451c4531efd7e |
| git_dirty at stage starts | false in root, QC, FQL, and DQC |
| Tests | pytest not run |
| Static checks | py_compile for the three v1.9e scripts and git diff --check passed |
| Submodule changes | None |

A cap-wrapper invocation initially parsed the wrong free-memory field and exited
before launching a v1.9e Python process. The corrected wrapper was used for
all stages; no experiment output was produced by the failed invocation.

### Memory policy and stage timings

Before execution, free -g reported 15 GiB total and 11 GiB available
(MemAvailable=12,025,896 KiB). The per-process MemoryMax was
4,925,807,001 bytes (4.588 GiB), calculated as min(40% of available RAM,
12 GiB). Each stage ran in its own systemd user scope with a 1-second RSS
watcher and /usr/bin/time -v. No RSS watchdog abort record was written.

| Stage | Wall time | Maximum RSS (KiB) | Exit |
|---|---:|---:|---:|
| D5 before, task 1 | 6.83 s | 1,358,248 | 0 |
| D5 before, task 2 | 6.71 s | 1,358,096 | 0 |
| Robot-conditioned potentials, task 1 | 48.42 s | 2,769,820 | 0 |
| Robot-conditioned potentials, task 2 | 49.63 s | 2,770,960 | 0 |
| Combined graph and target, task 1 | 7.90 s | 1,327,996 | 0 |
| Combined graph and target, task 2 | 8.01 s | 1,328,884 | 0 |
| D5 after, task 1 | 6.79 s | 1,358,516 | 0 |
| D5 after, task 2 | 6.81 s | 1,357,468 | 0 |
| Target reload validation | 0.47 s | 105,760 | 0 |
| QC graph, task 1, 300k and 12 evaluations | 25:00.72 | 2,906,188 | 0 |

The QC run used actor_type=best-of-n, actor_num_samples=32, alpha=100,
batch_size=256, discount=0.995, seed=0, sparse=false, and 300,000 updates.
The graph target was discounted, h=5; evaluations used 50 episodes every
25,000 updates.

### D5 — within-layout cost variation and approach segments

Within-layout standard deviations use noncontact stationary graph nodes,
grouped by the same two cube cells and support states. The approach analysis
uses chunk-boundary nodes with a stationary cube within 40 frames before
contact. Each approach bin contains the same number of nodes in both versions.

| Task | Graph | Groups with ≥2 nodes | Groups with ≥2 finite C | Within-group C std p50 / p90 | Fraction std <1 | Approach nodes | Spearman: remaining frames vs C |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | v1.9d before | 10,975 | 10,895 | 0.0000 / 12.9099 | 0.541349 | 85,994 | 0.031301 |
| 1 | v1.9e after | 10,975 | 10,895 | 9.9064 / 19.2265 | 0.012483 | 85,994 | 0.004649 |
| 2 | v1.9d before | 10,975 | 10,895 | 0.0000 / 12.9099 | 0.550252 | 85,994 | 0.033812 |
| 2 | v1.9e after | 10,975 | 10,895 | 9.5192 / 18.7945 | 0.011932 | 85,994 | 0.007536 |

Mean C by remaining-frames bin:

| Task | Remaining frames | Nodes | v1.9d C mean | v1.9e C mean |
|---:|---:|---:|---:|---:|
| 1 | 0–10 | 20,149 | 391.2069 | 387.3885 |
| 1 | 10–20 | 22,363 | 394.2792 | 390.4671 |
| 1 | 20–30 | 21,437 | 396.6339 | 388.4543 |
| 1 | 30–40 | 22,045 | 398.5117 | 389.0218 |
| 2 | 0–10 | 20,149 | 390.5839 | 386.2191 |
| 2 | 10–20 | 22,363 | 393.6182 | 389.4708 |
| 2 | 20–30 | 21,437 | 395.8789 | 387.5437 |
| 2 | 30–40 | 22,045 | 397.7599 | 388.3479 |

### Robot-conditioned potential statistics

The top-16 primitive candidates are ranked by T_manip + 10.5 + C_layout.
For candidates with dθ ≤80, the assigned potential is the minimum dθ + v.
Rows without a qualifying candidate use the fallback C_layout + 10.5.

| Task | Placement-event nodes with potential | Stationary nodes | Stationary nodes with finite potential | dθ-selected nodes | Fallback nodes | Fallback / stationary | Selected dθ p50 / p90 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,950 | 102,789 | 84,547 | 82,954 | 1,593 | 1.5498% | 23.3304 / 58.4092 |
| 2 | 1,950 | 102,789 | 84,547 | 82,979 | 1,568 | 1.5255% | 23.2238 / 58.2656 |

Unique graph nodes receiving a potential, including placement events, were
86,497 for both tasks. Fallback was 1.8842% of finite-potential stationary
nodes for task 1 and 1.8546% for task 2.

### G4 — direct reset costs and shortest route

All 50 reset starts per task had a finite direct C_start; none were unreachable
or out of vocabulary. Ratios use the specified QC TD median episode lengths
(64 frames for task 1 and 140 frames for task 2).

| Task | Reachable starts | Unreachable / OOV | C_start p10 / p50 / p90 | C_start p50 / TD success p50 | γ |
|---:|---:|---:|---:|---:|---:|
| 1 | 50/50 | 0 / 0 | 161.331 / 201.651 / 269.991 | 3.151× (TD p50 64) | 0.995 |
| 2 | 50/50 | 0 / 0 | 433.830 / 440.741 / 469.788 | 3.148× (TD p50 140) | 0.999 |

For task 1 seed 0, the first shortest-route primitive was 6375 and moved
cube 1. The layout route contained two primitives, IDs 6375 and 1621; it did
not move cube 0 first.

### Combined graphs and h=5 discounted targets

Target statistics are over loss-mask rows. Normalized target quantiles are
y × (1−γ). Capped fraction is source=2 among loss-mask rows. Target NPZ SHA256
is the file checksum; target content hash is the metadata value in targets.json.

| Task | γ | Graph hash | Reachability | Valid / loss mask | Capped | y mean / p50 / p90 / max | (1−γ)y p10 / p50 / p90 | Data / bridge / layout route nodes | Target NPZ SHA256 | Target content hash |
|---:|---:|---|---:|---|---:|---|---|---|---|---|
| 1 | 0.995 | 1d04d429f13f903187f2ad15947659e6cff94a57f407dabb2de3518649956d7b | 0.987387 | 0.996 / 0.996 | 0.012677 | 172.0625 / 174.9564 / 185.2019 / 200 | 0.775901 / 0.874782 / 0.926009 | 0.484% / 4.880% / 94.636% | e0e769e3384c3b2d16d3096b51d4b5a7be191767e58f04f62886f7eb9998291f | 094d6d69550d6c31b241bd005fa97691e92ee3c2ad9863192796a98d54b0da14 |
| 2 | 0.999 | 369fc31b0e76aa0faec33879b308c15a3bc1ed0776ce5dcd2c9e82ea507d2600 | 0.987478 | 0.996 / 0.996 | 0.012585 | 341.5773 / 338.3977 / 402.3654 / 1,000 | 0.258933 / 0.338398 / 0.402365 | 0.730% / 5.320% / 93.950% | 90dd4e2457e3ccfbf458492598888ec869cdc8141844616124e999b870888464 | 9a9c90b49b56fc9e55375bbd691488d5c89b8bcc82cf321d0775aad2832eba63 |

Both target artifacts loaded successfully with expected task dataset IDs,
graph hashes, h=5, gamma, and 1,000,000 rows.

### QC graph task 1 performance

Evaluations used 50 episodes at each checkpoint. Final success is the mean of
the last four evaluations (225k–300k); AUC is trapezoidal area normalized over
25k–300k. Threshold steps use strict success > threshold comparisons.

| Method | Success 25k / 50k / 75k / 100k / 125k / 150k / 175k / 200k / 225k / 250k / 275k / 300k | Last 4 mean | First >0.5 / >0.9 | AUC | Final critic loss | Final graph-target Spearman | Elapsed wall time |
|---|---|---:|---|---:|---:|---:|---:|---:|
| QC graph v1.9e, task 1 | 0.00 / 0.02 / 0.02 / 0.02 / 0.00 / 0.04 / 0.04 / 0.16 / 0.16 / 0.14 / 0.10 / 0.12 | 0.130 | — / — | 0.06909 | 1.501466 | 0.996143 | 25:00.72 |
| QC TD v1.8b, task 1 | — | 0.755 | — | — | — | — | Existing run |
| QC graph v1.8b, task 1 | — | 0.145 | — | — | — | — | Existing run |
| QC graph v1.9d, task 1 | — | 0.090 | — | — | — | — | Existing run |

Run directory:
outputs/cube-double-play/v19/v19e/runs/QC_graph/task1/seed0/qc/v19e-cube-t1-qc-graph-s0/cube-double-play-singletask-task1-v0/sd00020261115_140100/

Other artifacts: d5_before_task{1,2}.json, d5_after_task{1,2}.json,
potentials/task{1,2}/, graphs/task{1,2}/, target_validation.json,
logs/, and memory_cap.txt under outputs/cube-double-play/v19/v19e/.
Run commands are in RUN_v1.9.md.

## Push 명령

- QC (graph-critic): 변경 없음.
- FQL (master): 변경 없음; detached at
  e8cd16eb490332924dfa2492097219f181765933, equal to origin/master.
- DQC (graph-critic): 변경 없음.
- Root (quasi_develop) pending commits:
  - 18c21ef Implement v1.9e robot-conditioned layout potentials
  - this results-report commit

Commands to run manually, in the required repository order:

    cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
    cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
    cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
    cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
