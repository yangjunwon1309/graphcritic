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

## Push 명령

- QC (`graph-critic`): 변경 없음.
- FQL (`master`): 변경 없음; worktree remains detached at
  `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits: `8bc4893 Extend v1.9 transplant clearance to effector path`; `205c69d Apply effector clearance in v1.9 layout search`; `2de526a Use versioned v1.9b layout output path`; `d138b12 Match v1.9 starts by upper layout cells`; this results-report commit.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
