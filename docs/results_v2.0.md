Dataset: robomimic v0.1 MH low_dim, Can·Square (각 300 시연).

# Graph Critic v2.0 — robomimic MH simplified graph

Date: 2026-11-15  
Branch: `quasi_develop`; QC fork branch: `graph-critic`

## Decision summary

The workflow stopped at Can S1 as required by the specification. QC transition
rows aligned exactly, but the object-pose replay did not pass the 1 mm check and
the approved grasp-event detector found no qualifying closing event in any of
the 300 demonstrations. Square S1, graph construction, G1, and all policy runs
were not started. No robomimic training was performed.

The approved run plan was one seed-0 run for each of QC TD/QC graph × Can/Square;
the run count did not affect the S1 gate.

## Commits, clean state, and checks

| Repository / stage | Execution revision | State at final S1 start |
|---|---|---|
| Root | `15add55126c4c7dc7116e068cdea1927e3f49a9d` (`quasi_develop`) | clean |
| QC | `66eb7f74884a0d1c49506fc33b22c052d5415af9` (`graph-critic`) | clean |
| FQL | `e8cd16eb490332924dfa2492097219f181765933` (detached, `origin/master`) | clean |
| DQC | `341c52956ac445238cf95d71817451c4531efd7e` (`graph-critic`) | clean |

Implementation commits for this workflow are root `4f7e1dc` (v2.0 graph
workflow), `c00535f` (load adapter outside QC package shadowing), `2a1007d`
(guard simulator cleanup), `71b7bd9` (replay in demo-specific models), and
`15add55` (copy initial observations before state replay). QC commit `66eb7f7`
adds BC-only evaluation and graph-target checks. No FQL or DQC files changed.
All changes were committed before the final S1 run; the root worktree and all
three submodule worktrees were clean at its start.

| Check | Result |
|---|---|
| Root `tests/test_v20.py` | 4 passed |
| Root `tests/test_v18.py` | 13 passed; puzzle graph hash regression retained |
| QC `tests/test_v20_bc_eval.py` | 2 passed |
| `compileall` and `git diff --check` | Passed |
| S1 transition alignment | Passed, all compared arrays matched |
| S1 pose/event gate | Failed; see results below |

## Memory policy and stage timings

Before the final S1 process, `free -g` reported 15 GiB total and 11 GiB
available. The exact `MemAvailable` sample was 12,279,042,048 bytes; the hard
cap was `min(40% × MemAvailable, 12 GiB)` = 4,911,616,819 bytes (4.574 GiB).
The v2.0 processes ran one at a time in a user systemd scope, under the cap and
the one-second RSS watcher, and were measured with `/usr/bin/time -v`.
`XLA_PYTHON_CLIENT_PREALLOCATE=false` was set. No RSS abort record was written.

| Stage / attempt | Wall time | Maximum RSS | Exit | Note |
|---|---:|---:|---:|---|
| Early S1 import-path attempt | 2.05 s | 159,364 KiB | 1 | Root adapter was shadowed by QC's `envs` package; fixed before final S1 |
| Early S1 cleanup attempt | 10.09 s | 1,388,020 KiB | 1 | Wrapper lacked a direct `close`; cleanup was guarded |
| Pose replay before observation-copy correction | 3:16.16 | 1,509,380 KiB | 2 | Superseded after correcting simulator-backed observation views |
| Final Can S1 | 3:15.17 | 1,509,164 KiB | 2 | Gate failed on pose and event checks |
| Independent replay of the same 1,200 pose samples | 3:12.13 | 1,382,148 KiB | 0 | Reproduced the reported pose-error distribution |

The observed peaks were below the 4.55–4.57 GiB caps used for these attempts.
The final S1 and independent replay both completed without memory watchdog
termination.

## S1 — Can data, alignment, pose, and events

| Check | Result | Gate |
|---|---:|---|
| Dataset | Can MH low_dim, 300 demos; SHA256 `c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7` | — |
| Transition rows / observation dim / action dim | 62,756 / 23 / 7 | — |
| QC row alignment | 62,756 of 62,756; observations, next observations, actions, rewards, terminals, and masks all equal | Pass |
| Simulator pose samples | 1,200 | — |
| Position error p50 / p90 / p99 / max | 2.224 mm / 416.359 mm / 686.435 mm / 824.633 mm | **Fail**; max must be <1 mm |
| Samples with position error ≥1 mm | 624 / 1,200 | **Fail** |
| Quaternion-angle error p50 / max | 0.01312 rad / 1.89571 rad | Reported as additional pose diagnostic |
| Gripper-close event detection | 0 / 300 (0%) | **Fail**; at least 95% required |
| Usable grasp primitives | 0 / 300 | S1 did not produce usable events |

The pose audit replayed each sampled saved state in its demonstration-specific
model and compared the simulator's first seven `object` fields with the
demonstration observation. An independent run used the same deterministic
sample and reproduced the maximum and quantiles, so the gate result is not a
single-run aggregation artifact. Event counts use the approved thresholds:
object motion above 5 mm per five-frame window and a preceding decrease in
gripper opening. No alternative threshold was substituted.

| Worker skill | Demo length p10 / p50 / p90 (frames) |
|---|---:|
| Better | 107.0 / 136.0 / 179.2 |
| Okay | 127.9 / 176.0 / 233.5 |
| Worse | 181.0 / 270.5 / 491.6 |

### Stop point

The S1 gate requires QC row alignment, object-pose position error below 1 mm,
and event detection in at least 95% of demonstrations. Alignment passed; the
other two checks failed. Per the requested stop gate, Square S1 and S2–S4 were
not run. Therefore there are no D1/G1 results or Can/Square BC, QC TD, or QC
graph performance results.

Artifacts and logs are under `outputs/robomimic/can_mh/v20/`, including
`s1.json`, `events.json`, `logs/s1_final.time.log`, and the independent pose
sample audit log. The root v2.0 implementation, run commands, and tests are
committed; no model checkpoints or graph targets were generated.

## v2.0b continuation — corrected Can S1

Date: 2026-11-15. New outputs are under
`outputs/robomimic/can_mh/v20b/`; the v2.0 artifacts were not overwritten.
The user-selected plan is one seed-0 run per task and method, with MH data.

### Commits, clean state, and checks

| Item | Result |
|---|---|
| Root S1 implementation commit | `900c7a965bc116f0c0180c74b8341fed8fd736b7` |
| Corrected event-coverage commit | `041dc2d` |
| Root at corrected S1 start | `041dc2d`; clean |
| QC | `66eb7f74884a0d1c49506fc33b22c052d5415af9`; clean |
| FQL | `e8cd16eb490332924dfa2492097219f181765933`; detached, clean, equals `origin/master` |
| DQC | `341c52956ac445238cf95d71817451c4531efd7e`; clean |
| Root focused tests | `tests/test_v20b_events.py tests/test_v20.py`: **6 passed**, two warnings |
| Static checks | `py_compile` and `git diff --check`: passed |
| QC row alignment | Passed; all six arrays equal on 62,756 rows |

The first S1 attempt was retained under
`outputs/robomimic/can_mh/v20b/intermediate/first_pass_usable_gate/`. It
counted only events with a valid pre-grasp window toward the event-detection
rate. The corrected rerun counts the specified grasp-frame predicate and
reports usable pre-grasp primitives separately. The gate outcome is unchanged.

### Memory and S1 timing

Before the first S1 process, `free -g` reported 15 GiB total and 11 GiB
available. The per-stage cap was recomputed immediately before each process as
`min(40% × MemAvailable, 12 GiB)`. Both runs used a user systemd scope, a
1-second RSS watchdog, `/usr/bin/time -v`, and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. There was no RSS abort.

| Stage / attempt | MemoryMax | `/usr/bin/time -v` max RSS | Wall time | Exit / result |
|---|---:|---:|---:|---|
| Can S1, initial event-rate denominator | 4,903,723,008 B (4.567 GiB) | 1,242,200 KiB | 7.07 s | 2; superseded denominator |
| Can S1, corrected predicate denominator | 4,918,460,416 B (4.581 GiB) | 1,242,044 KiB | 7.07 s | 2; event gate failed |

### S1 — direct observation consistency and grasp events

Dataset: Can MH low_dim, 300 demonstrations; SHA256
`c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7`.
The simulator pose replay from v2.0 was removed; its large discrepancy may
reflect a mismatch in simulator replay model/state conventions, and was not
investigated further.

The 23D observation is robot EEF position (3), EEF quaternion (4), gripper
qpos (2), then a 14D object block: position (3), quaternion (4), object-to-EEF
relative position (3), and relative quaternion (4). Position consistency is
the requested direct `object_position + relative_position − eef_position`
error; it is reported without a gate.

| Data-only check | Result |
|---|---:|
| Object position + relative position − EEF position error, p50 / p99 | 27.765 mm / 503.253 mm |
| Post-grasp transport relative-position change per 5-frame window, p50 / p90 | 24.152 mm / 67.689 mm (13,861 windows) |

Gripper opening is `q0 − q1`.

| Signal | Min / max | p10 / p50 / p90 |
|---|---:|---:|
| `q0` | 0.000315 / 0.043489 | 0.022712 / 0.037260 / 0.039936 |
| `q1` | −0.041905 / 0.000071 | −0.039990 / −0.037292 / −0.021929 |
| Opening | 0.000997 / 0.081495 | 0.047678 / 0.074288 / 0.079903 |

The first object-motion frame is the end frame of the first five-frame window
with displacement above 5 mm. The first closing frame is the first decrease
segment in `q0−q1`.

| All-demo event order | Count / fraction |
|---|---:|
| Closing begins before first object motion | 1 / 300 (0.33%) |
| First object motion precedes closing | 299 / 300 (99.67%) |
| Same frame | 0 / 300 (0%) |
| One event absent | 0 / 300 (0%) |

| Event frame | p10 / p50 / p90 |
|---|---:|
| Closing onset | 52 / 80 / 143.1 |
| First object motion | 5 / 5 / 5 |

| Grasp definition | Predicate detections | Usable pre-grasp primitives | Rate / gate |
|---|---:|---:|---:|
| A: closing onset before first object motion | 1 / 300 | 0 / 300 | 0.33%; fail |
| B: low opening, object motion, stable EEF-object distance | 245 / 300 | 243 / 300 | 81.67%; fail |

A did not meet 95%, so B was selected. B also fell below 95%; the task stopped
at S1. The two B detections without usable primitives lacked a valid five-frame
pre-grasp window. QC transition alignment passed.

Twelve per-frame sample CSVs (four per skill, RNG seed 0) were written:

- Better: `event_samples/better_026.csv`, `better_150.csv`, `better_162.csv`, `better_182.csv`
- Okay: `event_samples/okay_101.csv`, `okay_117.csv`, `okay_264.csv`, `okay_280.csv`
- Worse: `event_samples/worse_204.csv`, `worse_212.csv`, `worse_221.csv`, `worse_244.csv`

Each CSV is under `outputs/robomimic/can_mh/v20b/` and contains frame,
`q0−q1` opening, five-frame object displacement, and EEF-object distance.

### Stop point

The selected B event predicate detected 245/300 demonstrations (81.67%), below
the required 95%. Per the S1 gate, no Can S2/S3, Square S1–S3, or S4 training
was started. Therefore there are no D1/G1, `dθ` F3, graph-target, or policy
performance results for v2.0b. The v2.0a pose-replay gate was replaced as
instructed; no simulator pose replay was run in this continuation.

Artifacts and stage logs are under `outputs/robomimic/can_mh/v20b/`; run
commands are in [RUN_v2.0b.md](RUN_v2.0b.md).

## v2.0c continuation — settling-aware Can S1 stop

### S1 tables

| Settling / movement metric | Result |
|---|---:|
| Can MH dataset SHA256 | `c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7` |
| QC-aligned transitions / observation dim / action dim | 62,756 / 23 / 7 |
| Demos with a settling interval | 144 / 300 |
| Settling frame p10 / p50 / p90 (settled demos) | 93.3 / 130.5 / 181.8 |
| Pre-settle maximum displacement p50 | 1.003 m |
| First post-settle 5-frame movement p10 / p50 / p90 | 107.6 / 150.5 / 199.0 (144 demos) |

| Object-block field | Observation slice | Dimension / order |
|---|---|---|
| Object position | `obs[9:12]` | 3 |
| Object quaternion | `obs[12:16]` | 4, xyzw |
| Relative translation | `obs[16:19]` | 3 |
| Relative quaternion | `obs[19:23]` | 4, xyzw |

The best tested translation convention was **world-frame object-to-EEF**:
`-obs[16:19]` best matched `object_position − eef_position`. Its residual was
27.765 / 503.253 mm (p50 / p99). Rotating the vector by the EEF xyzw
quaternion gave 187.063 / 895.770 mm; using the inverse rotation gave
192.322 / 895.803 mm. The best wxyz-order EEF-frame hypothesis had a 258.087 mm
p50 residual. These residuals are large, so the direct dataset consistency is
imperfect; the unrotated inverse sign is the closest of the tested conventions.
World EEF-object distance was 0.938 / 1.126 m (p50 / p99). In the selected
world-frame representation, post-grasp transport relative-position change per
5-frame window was 15.773 / 60.685 mm (p50 / p90, 5,444 windows).

| Gripper signal | Min / max | p10 / p50 / p90 |
|---|---:|---:|
| `q0` | 0.000315 / 0.043489 | 0.022712 / 0.037260 / 0.039936 |
| `q1` | −0.041905 / 0.000071 | −0.039990 / −0.037292 / −0.021929 |
| Opening `q0−q1` | 0.000997 / 0.081495 | 0.047678 / 0.074288 / 0.079903 |

| Event ordering / grasp criterion | Count | Rate / frame p10·p50·p90 |
|---|---:|---:|
| Closing onset before first post-settle movement | 136 / 300 | 45.33% |
| First movement before closing onset | 7 / 300 | 2.33% |
| Same frame | 1 / 300 | 0.33% |
| Closing or movement unavailable | 156 / 300 | 52.00% |
| Closing onset frame | 300 demos | 52 / 80 / 143.1 |
| Settled first movement frame | 144 settled demos | 107.6 / 150.5 / 199.0 |
| Definition A: closing onset before movement | 136 / 300 | 45.33%; 136 usable pre-grasp windows |
| Definition B: low opening, movement, stable world EEF-object distance | 92 / 300 | 30.67%; 92 usable pre-grasp windows |

| Primitive-table exclusions under selected definition B | Excluded demos |
|---|---:|
| Better | 72 |
| Okay | 67 |
| Worse | 69 |
| **Total** | **208** |

The event exclusions apply only to primitive extraction. All 62,756 aligned
transition rows remain available to data-graph and target inputs; those later
artifacts were not created because S1 failed.

### Decision and S1 checks

Definition A was below the revised 80% threshold, so definition B was selected.
B detected 92/300 demonstrations (30.67%), also below 80%; Can stopped at S1.
QC transition alignment passed for all 62,756 rows and all compared arrays.
Square S1, Can/Square S2–S3, G1, and S4 were not run. No graph, target, dθ
checkpoint, or policy run was produced. The v2.0 simulator-pose replay had a
416.359 mm position-error p90; a simulator/demo state or frame-convention
mismatch is a possible cause and was not investigated further, as requested.

The twelve sampled per-frame CSVs (seed 0, four per worker skill) include
settling frame, first movement, closing start, and grasp frame columns:

- Better: `outputs/robomimic/can_mh/v20c/event_samples/better_026.csv`, `better_150.csv`, `better_162.csv`, `better_182.csv`
- Okay: `outputs/robomimic/can_mh/v20c/event_samples/okay_101.csv`, `okay_117.csv`, `okay_264.csv`, `okay_280.csv`
- Worse: `outputs/robomimic/can_mh/v20c/event_samples/worse_204.csv`, `worse_212.csv`, `worse_221.csv`, `worse_244.csv`

Artifacts and stage logs are under `outputs/robomimic/can_mh/v20c/`; the
superseded first coordinate assumption is retained in
`intermediate/first_coordinate_assumption/`. Commands are in
[RUN_v2.0c.md](RUN_v2.0c.md).

### Commits, clean state, memory, and timing

| Stage | Root execution commit | `git_dirty` at start |
|---|---|---|
| Initial Can S1 run | `26f3fd6` | `false` in root, QC, FQL, DQC |
| Final Can S1 coordinate audit | `573611e` | `false` in root, QC, FQL, DQC |

QC stayed clean at `66eb7f7`; FQL was clean and detached at `e8cd16e` (equal to
`origin/master`); DQC stayed clean at `341c529`. v2.0c root commits are
`26f3fd6 Correct robomimic events for v2.0c` and
`573611e Audit v2.0c relative position conventions`. No submodule was modified.
`py_compile` and `git diff --check` passed; pytest was not run.

Before both S1 processes `free -g` showed 15 GiB total and 11 GiB available.
Each ran alone in a user systemd scope with
`MemoryMax=min(40% × MemAvailable, 12 GiB)`, a one-second RSS watcher, and
`/usr/bin/time -v`; XLA preallocation was disabled. Neither run wrote an RSS
abort record.

| S1 attempt | MemAvailable | MemoryMax | Wall time | Max RSS | Exit |
|---|---:|---:|---:|---:|---:|
| Initial coordinate assumption (event result superseded for transform audit) | 12,300,075,008 B | 4,920,030,003 B (4.582 GiB) | 7.07 s | 1,242,544 KiB | 2 (80% event gate) |
| Final coordinate-convention audit | 12,309,663,744 B | 4,923,865,497 B (4.586 GiB) | 7.07 s | 1,248,164 KiB | 2 (80% event gate) |

## push 명령

- QC (`graph-critic`): `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits:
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
  - `636b31a` is the earlier v2.0b report-list update. This v2.0c report commit is current `HEAD`; its exact hash and title appear in the root command output below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
