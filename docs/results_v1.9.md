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

## Stop point

The workflow stopped after S3 because G2″ failed. S4 combined graph / start
state diagnostics (G4) and S5 QC graph training were not run. No v1.9 QC
performance values are available. The fixed 40k `dθ` checkpoint and v1.8b
graphs were not modified.

## Artifact paths

- Primitive artifact and D1 summary: `outputs/cube-double-play/v19/primitives/`
- 10% task 1 premeasure and extrapolation: `outputs/cube-double-play/v19/premeasure/task1_v4/`
- Task 1 and task 2 layout graphs: `outputs/cube-double-play/v19/layout/task1/`, `outputs/cube-double-play/v19/layout/task2/`
- G2″ summary and per-primitive JSONL: `outputs/cube-double-play/v19/g2_replay_audit.json`, `outputs/cube-double-play/v19/g2_replay_audit.rows.jsonl`
- Stage logs and caps: `outputs/cube-double-play/v19/logs/`, `outputs/cube-double-play/v19/memory_cap*.txt`
- Watchdog abort record: `outputs/cube-double-play/v19/memory_abort_g2.json`
- Run commands: [RUN_v1.9.md](RUN_v1.9.md)

## Push 명령

- QC (`graph-critic`): 변경 없음.
- FQL (`master`): 변경 없음; worktree is detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits: `43b32c1 Bound v1.9 replay audit memory`; `2a4cc18 Include stack support cells in v1.9 vocabularies`; `7a303ec Add v1.8c cube target diagnostics`; `c045670 Fix v1.8c task environment lookup`; `48488ca Optimize v1.8c start matching`; `29c4946 Allow float32 cost precision in v1.8c target audit`; `6265eae Record v1.8c cube target results`; `bba90e9 Model v1.9 primitive memory in premeasure gate`; `65dc072 Extrapolate v1.9 search RSS from prepared baseline`; `369875c Bound v1.9 layout search memory`; `88e25b2 Bound v1.9 layout Dijkstra queue memory`; `447daf2 Use compact states for v1.9 layout search`; `aa766de Implement v1.9 cube layout potentials`. The v1.9 results-report commit is the current HEAD; its exact hash and title are shown by the command below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
