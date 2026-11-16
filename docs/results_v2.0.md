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

## v2.0d continuation — switch before first object movement

Date: 2026-11-16. New artifacts are under
`outputs/robomimic/{can,square}_mh/v20d/`; earlier v2.0 results were not
overwritten. The h5py contract dump and S1 movement scan were completed for
both tasks. Both passed transition alignment and first-movement detection,
but neither dataset had any eligible pre-movement chunk-boundary nodes. The
switch graph therefore had no cross-demonstration source values, no finite
direct start costs, and no possible gamma selection. G1 failed because its
pre-movement increase statistic had no samples; no policy run was started.

### Data contract — direct h5py inspection

The files were opened directly with h5py, without the QC loader, for the
contract and observation-field inspection. The complete `data.attrs`,
`env_args`, sampled values of `robot0_eef_pos` and `object[0:7]` at frames 0–9
and five intermediate frames, and each sampled demo's observation keys and
full array shapes are preserved in the linked JSON artifacts.

| Task | HDF5 dataset / SHA256 | `env_name` / version / type | Demos / transitions | Obs/action dims | First-ten-frame jumps >5 cm |
|---|---|---|---:|---:|---:|
| Can | MH low_dim / `c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7` | `PickPlaceCan` / `1.5.1` / 1 | 300 / 62,756 | 23 / 7 | 300/300 demos; 300/2,700 adjacent transitions |
| Square | MH low_dim / `da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d` | `NutAssemblySquare` / `1.5.1` / 1 | 300 / 80,731 | 23 / 7 | 300/300 demos; 300/2,700 adjacent transitions |

Both environments use the same full environment configuration: `has_renderer=false`,
`has_offscreen_renderer=false`, `ignore_done=true`, `use_object_obs=true`,
`use_camera_obs=false`, `control_freq=20`, `robots=["Panda"]`,
`camera_depths=false`, `camera_heights=84`, `camera_widths=84`,
`lite_physics=false`, and `reward_shaping=false`. The controller is
`BASIC`, with a `right` body using `OSC_POSE`; `input_min=-1`, `input_max=1`,
`output_min=[-0.05,-0.05,-0.05,-0.5,-0.5,-0.5]`,
`output_max=[0.05,0.05,0.05,0.5,0.5,0.5]`, `kp=150`, `damping=1`,
`impedance_mode="fixed"`, `kp_limits=[0,300]`, `damping_limits=[0,10]`,
`position_limits=null`, `orientation_limits=null`, `uncouple_pos_ori=true`,
`control_delta=true`, `interpolation=null`, `ramp_ratio=0.2`,
`input_ref_frame="world"`, and gripper `{type:"GRIP"}`.

| HDF5 observation key | Shape in each sampled demo | QC concatenated observation slice |
|---|---:|---|
| `robot0_eef_pos` | `(T, 3)` | `obs[0:3]` |
| `robot0_eef_quat` | `(T, 4)` | `obs[3:7]` |
| `robot0_gripper_qpos` | `(T, 2)` | `obs[7:9]` |
| `object` | `(T, 14)` | `obs[9:23]` |
| `robot0_eef_quat_site` | `(T, 4)` | Not concatenated |
| `robot0_gripper_qvel` | `(T, 2)` | Not concatenated |
| `robot0_joint_pos` | `(T, 7)` | Not concatenated |
| `robot0_joint_pos_cos` | `(T, 7)` | Not concatenated |
| `robot0_joint_pos_sin` | `(T, 7)` | Not concatenated |
| `robot0_joint_vel` | `(T, 7)` | Not concatenated |

The `object` block begins with position (3) and quaternion (4). The three
sampled demonstrations per task were `demo_0`, `demo_100`, and `demo_50`
(better, okay, worse); exact frame samples and full `env_args` are in
[Can data contract](../outputs/robomimic/can_mh/v20d/data_contract.json) and
[Square data contract](../outputs/robomimic/square_mh/v20d/data_contract.json).
Every demo had a >5 cm adjacent-frame jump in its first ten frames. This was
recorded as requested and did not change the movement rules.

| Task | Sampled demo lengths (`demo_0` / `demo_100` / `demo_50`) |
|---|---:|
| Can | 118 / 156 / 310 frames |
| Square | 127 / 258 / 503 frames |

### S1 — first movement and candidate windows

Frames 0–2 were excluded. First movement was the first sliding five-transition
window starting at frame 3 or later with displacement at least 5 mm. Source
nodes were stationary five-frame chunk-boundary windows with position change
below 3 mm and orientation change below 3°, ending strictly before that move.

| Task | QC-aligned rows | Movement detected | First-move frame p10 / p50 / p90 (better / okay / worse) | Pre-move nodes per demo p10 / p50 / p90 | Demos excluded from source candidates |
|---|---:|---:|---|---|---:|
| Can | 62,756/62,756; all six arrays equal | 300/300 (100%) | `8/8/8` for each skill | `0/0/0` | 0 |
| Square | 80,731/80,731; all six arrays equal | 300/300 (100%) | `8/8/8` for each skill | `0/0/0` | 0 |

The eligible chunk-boundary windows began at frame 5 and ended at frame 10,
after the detected move at frame 8. Thus, despite complete movement detection,
there were no nodes before movement to use as cross-demonstration switch
sources. All rows remained in the temporal data graph and its own-demo costs.

### S2 — graph variants and D1

For both tasks, `C_own` was computed on each demonstration's temporal graph,
with the first-success row set to zero. The graph variants added the requested
pre-movement source potentials, but the source set was empty. The V1 and V2
`graph_arrays.npz` files were byte-identical within each task because `τ` had
no candidate pair to evaluate. No start cost was available, so the specified
start-cost-based γ and QC-format targets could not be generated. G0 own-demo
cost arrays were saved; target arrays were omitted for the same missing-γ
reason.

| Task | Variant | Pre-move source nodes / assigned | Assigned fraction | Recipient demos by skill | Nodes with C below G0 | C decrease p50 / p90 | Graph finite rows / G0 rows | Start cell matches / 50 | C_start p10 / p50 / p90 | C_start / skill demo p50 | γ |
|---|---|---:|---:|---|---:|---|---:|---:|---|---|---|
| Can | V1 dθ | 0 / 0 | N/A (0/0) | 0 / 0 / 0 | 0 (0%) | N/A | 62,755 / 62,756 | 0/50 | N/A | N/A | N/A |
| Can | V2 physical | 0 / 0 | N/A (0/0) | 0 / 0 / 0 | 0 (0%) | N/A | 62,755 / 62,756 | 0/50 | N/A | N/A | N/A |
| Square | V1 dθ | 0 / 0 | N/A (0/0) | 0 / 0 / 0 | 0 (0%) | N/A | 80,731 / 80,731 | 0/50 | N/A | N/A | N/A |
| Square | V2 physical | 0 / 0 | N/A (0/0) | 0 / 0 / 0 | 0 (0%) | N/A | 80,731 / 80,731 | 0/50 | N/A | N/A | N/A |

Recipient counts are better / okay / worse. For reference, median own-demo
lengths were Can 136 / 176 / 270.5 frames and Square 173 / 259 / 323 frames;
ratios could not be calculated without finite `C_start` values. The JSON
reports `source_assignment_fraction=0.0` as a zero sentinel for the empty
denominator; mathematically, that fraction is undefined. The one-row Can
finite-cost difference is in the full temporal graph summary and does not
represent a switch assignment.

V2's `p75` rates, calculated over pre-movement transitions, were:

| Task | `v_ref` (m/frame) | `ω_ref` (rad/frame) | `g_ref` (opening/frame) | Transitions |
|---|---:|---:|---:|---:|
| Can | 0.00726848 | 0.01273408 | 0.00731715 | 1,514 |
| Square | 0.00528727 | 0.01394885 | 0.00731719 | 1,504 |

V1's QRL+IQE model was not trainable: there were zero pre-movement training
pairs, zero of the requested 20,000 updates were run, and held-out F3 is N/A.

### G1 — better-demo holdout

Ten better demos per task were held out with seed 0. C was sampled every five
frames. The pre-movement states had no direct φ, so they were left unmatched;
all other states used the requested object-position/orientation matching and
nearest robot-window data-node C. As V1/V2 graph arrays were identical, G1 was
computed once per task and its result reused for the other variant.

| Task | Variant | Episodes / states | Episode Spearman(C,t) p10 / p50 / p90 | Unmatched states | Pre-move ΔC count / positive fraction | Moving ΔC count; mean / median; positive fraction | First-move ΔC p10 / p50 / p90 | G1 |
|---|---|---:|---|---:|---|---|---|---|
| Can | V1 dθ | 10 / 252 | −0.9793 / −0.9573 / −0.9248 | 22/252 (8.73%) | 0 / N/A | 220; −8.336 / −4.000; 19.09% | N/A | Fail |
| Can | V2 physical | 10 / 252 | −0.9793 / −0.9573 / −0.9248 | 22/252 (8.73%) | 0 / N/A | 220; −8.336 / −4.000; 19.09% | N/A | Fail |
| Square | V1 dθ | 10 / 330 | −0.9733 / −0.8961 / −0.6766 | 20/330 (6.06%) | 0 / N/A | 300; −7.690 / −4.000; 22.00% | N/A | Fail |
| Square | V2 physical | 10 / 330 | −0.9733 / −0.8961 / −0.6766 | 20/330 (6.06%) | 0 / N/A | 300; −7.690 / −4.000; 22.00% | N/A | Fail |

The Spearman criterion (median ≤−0.8) passed for Can and Square. The second
criterion, pre-movement positive-ΔC fraction ≤25%, had no evaluated chunks in
either task because there were no source potentials. It was therefore
unavailable and the combined G1 gate failed for both variants. No variant was
selected. The first-movement transition ΔC is also N/A because no pre-movement
C estimate existed to pair with the first moving state.

### Stop point and training

Per the selection rule, Can and Square stopped after G1 because neither V1 nor
V2 passed both criteria. The requested QC TD and QC graph runs, BC evaluation,
and post-training results were not started. Consequently there are no v2.0d
policy curves, AUCs, threshold steps, or success-length distributions. The
paper reference results remain context only: MH Can BC 86% / BC-RNN 100% and
Square BC 53% / BC-RNN 78%.

### Commits, clean state, checks, and memory

The canonical runs began with root, QC, FQL, and DQC worktrees clean. Root
stage revisions were `5949daa` for contract inspection, `54f7564` for the
corrected S1 scan, `7966b15` for graph construction, and `62dccf5` for direct
φ in pre-movement G1 states. QC remained clean at
`66eb7f74884a0d1c49506fc33b22c052d5415af9`; FQL was clean and detached at
`e8cd16eb490332924dfa2492097219f181765933` (equal to `origin/master`); DQC
remained clean at `341c52956ac445238cf95d71817451c4531efd7e`. No submodule
source changed. `py_compile` and `git diff --check` passed; pytest was not
run.

Before execution `free -g` reported 15 GiB total and 11 GiB available. Each
process ran alone in a user systemd scope with
`MemoryMax=min(40% × MemAvailable, 12 GiB)`, one-second psutil RSS monitoring,
and `/usr/bin/time -v`; `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Caps ranged
from about 4.55 to 4.59 GiB. No RSS abort JSON was written.

| Task / stage | Wall time | `/usr/bin/time -v` max RSS | Exit / note |
|---|---:|---:|---|
| Can contract | 1.04 s | 54,892 KiB | 0 |
| Can S1, corrected sliding scan | 7.07 s | 1,151,292 KiB | 0; gate passed |
| Can V1 graph | 16.13 s | 1,313,636 KiB | 0 |
| Can V2 graph | 16.13 s | 1,314,720 KiB | 0 |
| Can G1, superseded scoring attempt | 1:45.86 | 262,264 KiB | 2; corrected direct-φ rule |
| Can G1, corrected | 1:44.78 | 261,372 KiB | 2; gate failed |
| Square contract pilot | 1.04 s | 55,116 KiB | 0; archived order pilot |
| Square S1 pilot | 7.07 s | 1,163,544 KiB | 0 |
| Square V1 graph pilot | 16.12 s | 1,328,516 KiB | 0 |
| Square V2 graph pilot | 16.12 s | 1,328,104 KiB | 0 |
| Square G1 pilot | 3:03.36 | 312,680 KiB | 2; archived order pilot |
| Square S1, canonical sequential run | 7.07 s | 1,193,236 KiB | 0 |
| Square V1 graph, canonical | 16.13 s | 1,328,704 KiB | 0 |
| Square V2 graph, canonical | 16.12 s | 1,328,520 KiB | 0 |
| Square G1, canonical | 3:03.43 | 311,520 KiB | 2; gate failed |
| Square V2 G1 | — | — | Reused V1 result; graph arrays identical |

The first Can S1 scan used chunk boundaries to detect movement and reported
frame 10; it was superseded by the specified sliding-window scan. An initial
Square pilot was also run before Can G1 completed. It was retained under
`outputs/robomimic/square_mh/v20d/intermediate/initial_square_order/`; the
canonical Square S1→G1 results above were rerun after Can G1, in the requested
order. The final runbook records when the identical V1/V2 G1 result may be
reused.

Artifacts: [Can v20d](../outputs/robomimic/can_mh/v20d/),
[Square v20d](../outputs/robomimic/square_mh/v20d/), and
[run commands](RUN_v2.0d.md). The `graphs/{v1,v2}/d1.json` files include graph
hashes, rate estimates, start diagnostics, and F3 status; `g1.json` files
contain the per-episode sampled C traces and gate calculations.

## v2.0e continuation — exclude initial teleport frames

Date: 2026-11-16. New diagnostics are under
`outputs/robomimic/{can,square}_mh/v20e/`; previous v2.0 artifacts were not
overwritten. Can passed transition alignment and first-movement detection, but
had no eligible pre-movement chunk nodes and failed the additional S1 timing
gate. Per that stop gate, the canonical run stopped before graph construction;
Square contract and reset diagnostics were completed, but Square S1 and all
later stages were not started.

### Data contract and reset diagnostics

The datasets were opened with h5py directly, without the QC loader. Both use
the `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, and `object`
fields for the QC 23D observation. Full `data.attrs` / `env_args`, sampled
observation keys and shapes, and `object[0:7]` plus EEF positions at frames
0–9 and five intermediate frames for three demonstrations are in each linked
contract artifact. The observation mapping is:

| HDF5 key | Field | QC observation slice |
|---|---|---|
| `robot0_eef_pos` | EEF position (3) | `obs[0:3]` |
| `robot0_eef_quat` | EEF quaternion (4) | `obs[3:7]` |
| `robot0_gripper_qpos` | Gripper qpos (2) | `obs[7:9]` |
| `object` | Object block (14; position 3, quaternion 4 first) | `obs[9:23]` |

| Task | HDF5 dataset / SHA256 | Environment / version / type | Demos / transitions | Obs / action | First 10 frames: demos with >5 cm jump; transitions |
|---|---|---|---:|---:|---|
| Can | MH low_dim / `c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7` | `PickPlaceCan` / `1.5.1` / 1 | 300 / 62,756 | 23 / 7 | 300/300; 300/2,700 |
| Square | MH low_dim / `da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d` | `NutAssemblySquare` / `1.5.1` / 1 | 300 / 80,731 | 23 / 7 | 300/300; 300/2,700 |

Both `env_args` have the same configuration: Panda, `BASIC` controller with
`OSC_POSE` and `GRIP`, 20 Hz, object observations enabled, camera observations
and renderers disabled, and `reward_shaping=false`; the complete attributes
and controller arguments are preserved in the JSON files. Sampled demos were
`demo_0`, `demo_100`, and `demo_50` (better / okay / worse), with lengths
118 / 156 / 310 frames for Can and 127 / 258 / 503 for Square. Their per-key
shapes and all requested frame samples are in the artifacts.

Reset checks used seeds 0–49 and ten zero-action environment steps after
reset. A stable frame is the end of the first five-transition window with
position span under 3 mm and orientation span under 3 degrees.

| Task | Per-step object displacement p50 / p90 | Per-seed max displacement p50 / p90 | Any step >5 cm | Stable frame found | Stable frame index p10 / p50 / p90 | `C_start` |
|---|---:|---:|---:|---:|---|---|
| Can | 0.028 / 0.057 mm | 0.055 / 0.082 mm | 0/50 | 50/50 | 5 / 5 / 5 | N/A; no source potentials |
| Square | 1.541 / 23.401 mm | 35.010 / 35.010 mm | 0/50 | 0/50 | N/A | N/A; graph not built |

Can `C_start` would use the first stable reset observation (frame 5), but could
not be computed because S1 produced no source nodes. Square had no stable
window in its first ten zero-action steps, and its graph stage was not run.

### S1 — initial jumps, valid start, and source nodes

For each demo, `j*` is the destination frame of the last >5 cm adjacent
position transition among the first 20 frames; `s0=j*+3`. The first movement
is the endpoint of the first five-transition window starting at or after
`s0` with displacement at least 5 mm. A source node must be a stationary
(<3 mm position span, <3° orientation span) five-frame chunk-boundary window
fully at/after `s0` and ending before first movement. Frames before `s0` were
excluded from these checks and V2 rate estimates, while remaining in temporal
edges and own-demo costs.

| Can S1 metric | Result |
|---|---:|
| QC-aligned transitions | 62,756/62,756; observations, next observations, actions, rewards, terminals, and masks all equal |
| `j*` frame p10 / p50 / p90; demos | 1 / 1 / 1; 300/300 |
| Position difference across `j*` p50 | 0.909 m |
| `s0` frame p10 / p50 / p90 | 4 / 4 / 4 |
| Position std norm in first 10 frames after `s0`, p50 | 14.078 mm |
| First movement detected | 300/300 (100%) |
| First movement frame p10 / p50 / p90, better | 9 / 9 / 9 |
| First movement frame p10 / p50 / p90, okay | 9 / 9 / 9 |
| First movement frame p10 / p50 / p90, worse | 9 / 9 / 9 |
| Pre-movement nodes per demo p10 / p50 / p90 | 0 / 0 / 0 |
| Demos with at least one pre-movement node | 0/300 (0%) |
| Demos excluded for movement not detected | 0 |

| S1 gate | Required | Result |
|---|---:|---|
| QC row alignment | Exact | Pass |
| First movement detected | ≥80% | 100% — Pass |
| Demos with ≥1 source node | ≥80% | 0% — **Fail** |
| Median first movement frame | ≥ median `s0` + 20 (≥24) | 9 — **Fail** |
| Overall Can S1 | All gates | **Fail; stop** |

The earliest chunk-boundary window wholly after `s0` ended at frame 10, while
the movement window ended at frame 9. Thus no pre-movement source node could
be assigned even though every demo had a detected first movement. The object
also remained variable after `s0` (first-10-frame position std p50 14.078 mm).

### Stop point and unrun stages

Can failed the required source-node coverage and first-movement timing gates.
The canonical workflow stopped before Can S2/G1 and before Square S1, as well
as before both tasks' dθ training, V1/V2 graph and target builds, F3, D1/G1,
gamma selection, or S4 policy training. Square's h5py contract and reset
probe above are diagnostics only; its S1 scan was not started. No discounted
targets or policy performance results are available for v2.0e.

### Commits, checks, memory, and timing

All experiment stages started with root, QC, FQL, and DQC worktrees clean.
Root implementation revisions were `8c0f6cd` for the initial contract/reset
workflow and `e9172dc` for the corrected QC import path used by the successful
reset retry and Can S1. QC stayed clean at
`66eb7f74884a0d1c49506fc33b22c052d5415af9`; FQL was clean and detached at
`e8cd16eb490332924dfa2492097219f181765933` (equal to `origin/master`); DQC
stayed clean at `341c52956ac445238cf95d71817451c4531efd7e`. No submodule
source changed. `py_compile` and `git diff --check` passed; pytest was not
run. An initial Can reset attempt failed at import before running the
environment; its import path was corrected before the successful retry.

Before execution `free -g` showed 15 GiB total and 11 GiB available. Each
process ran alone in a user systemd scope with
`MemoryMax=min(40% × MemAvailable, 12 GiB)`, a one-second psutil RSS watcher,
`/usr/bin/time -v`, and `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Caps were
4.522–4.558 GiB; no RSS abort record was written.

| Task / stage | MemoryMax | Wall time | Max RSS | Exit / note |
|---|---:|---:|---:|---|
| Can contract | 4,894,475,878 B | 1.04 s | 119,104 KiB | 0 |
| Square contract | 4,889,849,036 B | 1.04 s | 119,704 KiB | 0 |
| Can reset initial attempt | 4,886,942,515 B | 110,612 KiB | 1.04 s | 1; import error before environment steps |
| Can reset, corrected import | 4,874,674,176 B | 21.15 s | 1,310,148 KiB | 0 |
| Square reset, 50 seeds × 10 steps | 4,856,445,337 B | 22.16 s | 1,322,692 KiB | 0 |
| Can S1, valid-start scan | 4,863,918,080 B | 7.07 s | 1,178,620 KiB | 2; S1 gates failed |

Artifacts: [Can v20e](../outputs/robomimic/can_mh/v20e/) and
[Square v20e](../outputs/robomimic/square_mh/v20e/). Contract JSON files hold
the full environment attributes and sampled observations; reset diagnostics
are in `reset_zero_action.json`, and Can's movement / gate details are in
`s1_valid_start.json`. Commands are in [RUN_v2.0e.md](RUN_v2.0e.md).


## v2.0f continuation — corrected object pose slices

Date: 2026-11-16. New artifacts are under
`outputs/robomimic/{can,square}_mh/v20f/`; older v2.0–v2.0e results remain in
their sections as historical runs. Their movement and graph conclusions are
superseded: those runs treated `object[0:3]` as world position, while the
validated world pose is `object[7:10]` and `object[10:14]`.

### Corrected pose slice validation

Twenty demonstrations per task and frames 1–10 (200 state samples per task)
were restored with `reset_to`; simulator body pose was then compared with the
saved observation. Frame 0 was excluded from movement, stationary-window,
pre-move-node, and V2-rate calculations, while remaining in temporal data
edges and each demonstration's own cost.

| Task | Sim body | World position / quaternion slices | Position error p50 / p90 / max | Quaternion order and angle p50 / max | Relative position interpretation (p50 / p90 / p99 error) | Gate |
|---|---|---|---|---|---|---|
| Can | `Can_main` | `object[7:10]` / `object[10:14]` | 0 / 0 / 0 mm | `xyzw`; 0 / 0.0000024° (`wxyz` p50 / max 130.480 / 177.562°) | `object[0:3]` is EEF-frame EEF→object; 0.029 / 0.060 / 0.087 mm | Pass |
| Square | `SquareNut_main` | `object[7:10]` / `object[10:14]` | 0 / 0 / 0 mm | `xyzw`; 0 / 0.0000024° (`wxyz` p50 / max 132.021 / 172.098°) | `object[0:3]` is EEF-frame EEF→object; 1.456 / 19.843 / 36.925 mm | Pass |

The pose gate required maximum position error below 1 mm and maximum orientation
error below 1°. In both tasks the saved world position matched the object body
position exactly at the tested precision. The relative-translation errors
compare the EEF-frame vector, rotated to world using the EEF quaternion, with
`object_world_position − eef_world_position`; the raw unrotated world
subtraction had p50 error 479.737 mm for Can and 450.006 mm for Square. The
world quaternion order is confirmed as `xyzw`. Relative quaternion semantics
were not needed for the graph construction and are not inferred here.

### S1 — corrected first movement and source windows

The first movement is the first five-transition object-position displacement
of at least 5 mm after frame 0. A pre-move node is a five-frame chunk-boundary
window after frame 0, ending before first movement, with position span below
3 mm and orientation span below 3°.

| Task | Dataset SHA256 | QC-aligned rows | First movement detected | Skill | First-move frame p10 / p50 / p90 | Pre-move nodes per demo p10 / p50 / p90 |
|---|---|---:|---:|---|---|---|
| Can | `c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7` | 62,756/62,756; all compared arrays equal | 300/300 | Better | 51.8 / 72.5 / 105.1 | 8 / 12.5 / 19 |
| Can | same | same | same | Okay | 57.8 / 88.5 / 142.0 | 9 / 16 / 27 |
| Can | same | same | same | Worse | 68.9 / 136.0 / 186.7 | 12 / 25 / 35 |
| Square | `da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d` | 80,731/80,731; all compared arrays equal | 300/300 | Better | 6 / 6 / 6 | 0 / 0 / 0 |
| Square | same | same | same | Okay | 6 / 6 / 6 | 0 / 0 / 0 |
| Square | same | same | same | Worse | 6 / 6 / 6 | 0 / 0 / 0 |

S1 passed for both tasks: QC row alignment was exact and first movement was
detected in 100% of demonstrations, above the 80% threshold. Can had 5,489
pre-move source nodes across its demonstrations. Square had none: the first
movement came at frame 6, before a qualifying chunk-boundary stationary window
could end. This did not invalidate Square S1 under v2.0f, but it left no
cross-demonstration source potential for the subsequent graph.

### S2 — switch potentials, D1, targets, and F3

Both variants use the 2 cm object-cell grid, 64 nearest robot-window candidates,
`Λ=10.5` frames, and an 80-frame τ cap. V1 uses the window-5 EEF position,
6D rotation, and gripper features with QRL + IQE trained for 20,000 updates
under the v0.8 settings. Its held-out F3 is report-only. V2 uses the maximum
normalized EEF translation, rotation, and gripper-opening change, with p75
rates measured on valid pre-move transitions.

| Task | Variant | Sources / assigned φ | Assigned source fraction | Recipient demos by skill (better / okay / worse) | Nodes below G0; decrease p50 / p90 (frames) | Start cell matches; finite starts | `C_start` p10 / p50 / p90; γ | Target |
|---|---|---:|---:|---|---|---|---|---|
| Can | V1 dθ | 5,489 / 1,954 | 35.60% | 939 / 699 / 316 | 6,844 (10.91%); 57.784 / 268.159 | 42/50; 42/50 | 114.676 / 146.991 / 174.034; 0.995 | h=5 discounted, 62,756 rows |
| Can | V2 physical | 5,489 / 3,916 | 71.34% | 1,707 / 1,399 / 810 | 13,881 (22.12%); 64.663 / 269.410 | 42/50; 3/50 | 367.601 / 963.255 / 963.481; 0.999 | h=5 discounted, 62,756 rows |
| Square | V1 dθ | 0 / 0 | N/A | 0 / 0 / 0 | 0; N/A | 0/50; 0/50 | N/A; N/A | Not generated; no finite start cost |
| Square | V2 physical | 0 / 0 | N/A | 0 / 0 / 0 | 0; N/A | 0/50; 0/50 | N/A; N/A | Not generated; no finite start cost |

For Can V1, the ideal discount was 0.993220 and the selected value was 0.995;
`C_start` p50 relative to the skill-specific demonstration-length median was
1.081× / 0.835× / 0.543× for better / okay / worse. For V2 the corresponding
ratios were 7.083× / 5.473× / 3.561×. V2 had finite `C_start` for only 3 of
50 resets, despite 42 object-cell matches. Its p50 and γ use those three finite
starts. The Can V1 target content hash is
`913dcf92a0b028b0720d3bdc59185ba8a504ab526880548085b1a8255358c150`; V2 is
`1ace8b80865c5fd7d7e90db09fcb666fd8e3240cdac6454cd67713485e6ccf6f`.

| Task | V2 reference rates: `v_ref` m/frame / `ω_ref` rad/frame / `g_ref` opening/frame | V1 F3 held-out violation fraction | Held-out chunks | Distance p50 / p90; threshold |
|---|---|---:|---:|---|
| Can | 0.00582144 / 0.00901052 / 0.00007129; 30,014 transitions | 0.677761 | 5,288 | 12.677 / 279.829; 6.25 |
| Square | 0.00469219 / 0.01449887 / 0.00763249; 1,200 transitions | 0.545201 | 7,533 | 7.138 / 314.733; 6.25 |

D1 shows the important task difference: corrected Can poses create a usable
source set and finite reset costs, while Square has no eligible pre-move
sources. Its V1 dθ training still completed for the requested diagnostic, but
could not supply a potential or target.

### G1 — better-demo holdout

Ten better demonstrations per task were held out using seed 0. C was sampled
every five frames. Pre-move states use direct φ; other states use the nearest
object- and orientation-matched data node. The gate requires episode Spearman
median at most −0.8 and pre-move positive-ΔC fraction at most 25%.

| Task | Variant | Episodes / sampled states | Spearman p10 / p50 / p90 | Unmatched | Pre-move ΔC: n, mean / median, positive fraction | Moving ΔC: n, mean / median, positive fraction | First-move ΔC p10 / p50 / p90 | Gate |
|---|---|---:|---|---:|---|---|---|---|
| Can | V1 dθ | 10 / 251 | −1.000 / −0.982 / −0.949 | 112/251 (44.62%) | 27; −4.569 / −5.253; 11.11% | 93; −6.699 / −5.000; 16.13% | N/A | **Pass** |
| Can | V2 physical | 10 / 251 | −0.987 / −0.950 / −0.898 | 90/251 (35.86%) | 52; −11.684 / −2.382; 26.92% | 93; −6.699 / −5.000; 16.13% | −111.878 / −48.947 / −5.193 | Fail: pre-move increase above 25% |
| Square | V1 dθ | 10 / 330 | −0.961 / −0.858 / −0.743 | 10/330 (3.03%) | 0; N/A | 310; −8.145 / −3.500; 22.58% | N/A | Fail: pre-move increase fraction unavailable (no pre-move chunks) |
| Square | V2 physical | 10 / 330 | −0.961 / −0.858 / −0.743 | 10/330 (3.03%) | 0; N/A | 310; −8.145 / −3.500; 22.58% | N/A | Fail: pre-move increase fraction unavailable (no pre-move chunks) |

Can selected V1 because it passed both conditions; V2 failed the approach
increase limit. Square had no pre-move G1 chunks and no source values, so neither
variant could pass the combined gate. V1 and V2 Square G1 traces are identical
because their source set is empty. The Can V1 full graph hash is
`b16a7738c29970de6ee30f3a29d980e4b82bdd3305983c750aebfc8d2e32dd80`; its
held-out graph hash is
`4328398fb3bd2e592d46a1dbc9ea8eda373b9c774c074cb517947cd30b520222`. No
Square policy training was started.

### S4 — Can seed-0 training and checkpoint evaluation

Only the selected Can V1 graph passed G1. One QC TD run and one QC graph run
were trained; BC action proposals were evaluated alongside the same actors at
each checkpoint. Both runs used 300,000 offline updates, 25,000-update
intervals, 50 evaluation episodes, batch size 256, best-of-32, action chunks
of 5, alpha 100, learning rate `3e-4`, two Q-functions, layer normalization,
mean Q aggregation, `sparse=false`, seed 0, and XLA preallocation disabled.
The graph run used discounted targets with h=5 and γ=0.995. The QC TD settings
and robomimic setup followed the repository's established robomimic config.

| Method | Success at 25k / 50k / 75k / 100k / 125k / 150k / 175k / 200k / 225k / 250k / 275k / 300k | Last 4 mean | First >0.5 / >0.9 | AUC | Fresh final checkpoint success; successful length p50 | Train time |
|---|---|---:|---|---:|---|---:|
| QC TD policy | .14 / .24 / .18 / .20 / .18 / .22 / .44 / .58 / .64 / .82 / .68 / .82 | .740 | 200k / — | .423636 | 36/50 (.72); 108.5 frames | 2:03:17 |
| BC proposals from TD actor | .60 / .46 / .80 / .84 / .86 / .88 / .84 / .84 / .78 / .74 / .72 / .72 | .740 | 25k / — | .765455 | 37/50 (.74); 185 frames | evaluated with TD run |
| QC graph policy (V1) | .38 / .56 / .52 / .54 / .60 / .68 / .68 / .74 / .76 / .72 / .76 / .74 | .745 | 50k / — | .647273 | 36/50 (.72); 117 frames | 1:11:27 |
| BC proposals from graph actor | .60 / .50 / .84 / .84 / .96 / .88 / .82 / .84 / .74 / .78 / .80 / .66 | .745 | 25k / 125k | .784545 | 37/50 (.74); 184 frames | evaluated with graph run |

AUC is trapezoidal area normalized over 25k–300k; threshold steps use strict
`success > threshold`. Successful episode length p50 comes from a separate
fresh reset-seed-0 evaluation of the final checkpoint over 50 episodes. Its
success rates (72%/74%) differ from the training `eval.csv` values at 300k
because the evaluation RNG sequence is separate; the curve entries above are
left unchanged. BC rows are proposal-mode evaluations, not separately trained
BC policies. Their length and success figures use the same fresh final
checkpoint replay.

### Commits, clean state, checks, memory, and timing

All experiment stages started with root, QC, FQL, and DQC worktrees clean. Root
implementation commits for v2.0f were `0c4a4f8`, `0a6ca3c`, `49daf80`,
`065382d`, `6911a11`, `08cace2`, and `87ca7be`. QC remained clean at
`66eb7f74884a0d1c49506fc33b22c052d5415af9`; FQL remained clean and detached
at `e8cd16eb490332924dfa2492097219f181765933` (equal to `origin/master`); DQC
remained clean at `341c52956ac445238cf95d71817451c4531efd7e`. No submodule
source changed. `py_compile` and `git diff --check` passed; pytest was not
run. The QC graph preflight initially rejected the target validity mask; the
mask was corrected to match QC's valid rows before any graph updates, then
training completed. Earlier pose-validation attempts failed during setup and
were superseded by the passing retry. No experiment result was written over
v2.0–v2.0e outputs.

Stages ran sequentially in individual user systemd scopes with a 1-second
psutil watcher, `/usr/bin/time -v`, and
`MemoryMax=min(40% × MemAvailable, 12 GiB)`. `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
The observed caps ranged from 4.42 to 4.57 GiB; no successful stage was
terminated by the RSS watcher.

| Task / stage | Wall time | Maximum RSS | Result |
|---|---:|---:|---|
| Can pose validation, passing retry | 13.14 s | 1,281,784 KiB | Pass |
| Can S1 movement scan | 8.08 s | 1,263,988 KiB | Pass |
| Can dθ training, 20k | 13:29.61 | 1,617,408 KiB | Completed |
| Can V1 graph, corrected retry | 1:50.78 | 2,344,504 KiB | Completed |
| Can V1 G1, corrected retry | 2:27.38 | 1,408,928 KiB | Pass |
| Can V2 graph | 28.18 s | 1,400,564 KiB | Completed |
| Can V2 G1 | 1:41.74 | 263,620 KiB | Completed; gate failed |
| Can QC TD, 300k | 2:03:17 | 2,575,352 KiB | Completed |
| Can QC graph, 300k | 1:11:27 | 2,532,452 KiB | Completed |
| Can final-checkpoint episode-length replay | 9:45.36 | 2,477,096 KiB | Completed |
| Square pose validation | 13.12 s | 1,286,944 KiB | Pass |
| Square S1 movement scan | 7.07 s | 1,275,680 KiB | Pass |
| Square dθ training, 20k | 13:22.61 | 1,596,364 KiB | Completed |
| Square V1 graph / G1 | 26.23 s / 3:05.50 | 2,128,652 / 1,096,348 KiB | Completed; gate failed |
| Square V2 graph / G1 | 17.13 s / 2:55.44 | 1,410,740 / 297,848 KiB | Completed; gate failed |

The v1 G1 implementation initially had no direct cost for selected held-out
states; its corrected retry is reported above. The first Can graph target
validity mismatch and its corrected rerun are preserved under
`outputs/robomimic/can_mh/v20f/intermediate/target_validity_bug/` and the stage
logs. These setup corrections did not change the final gate outcomes.

Artifacts: Can validation, S1, graphs, targets, dθ, and training outputs are
under `outputs/robomimic/can_mh/v20f/`; Square diagnostics and graph outputs
are under `outputs/robomimic/square_mh/v20f/`. Main files include
`pose_validation.json`, `s1_movement.json`, `graphs/{v1,v2}/d1.json`,
`graphs/{v1,v2}/g1.json`, `final_checkpoint_episode_lengths.json`, and the
per-run `eval.csv` / `eval_bc.csv`. Commands are in [RUN_v2.0f.md](RUN_v2.0f.md).

## push 명령

- QC (`graph-critic`): `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits:
  - `87ca7be` Collect v2.0f final success lengths
  - `08cace2` Align v2.0f targets with QC chunk validity
  - `6911a11` Handle empty v2.0f G1 source sets
  - `065382d` Mask held-out v2.0f graph targets correctly
  - `49daf80` Read v2.0f pose from wrapped robosuite simulator
  - `0a6ca3c` Initialize robomimic observations in v2.0f pose audit
  - `0c4a4f8` Implement v2.0f corrected robomimic pose workflow
  - `c93337b` Record v2.0e reset and movement gate results
  - `e9172dc` Fix v2.0e QC import path
  - `8c0f6cd` Add v2.0e robomimic reset movement diagnostics
  - `a7d911f` Record v2.0d robomimic switch gate results
  - `62dccf5` Use direct potential for v2.0d pre-move G1 states
  - `7966b15` Build v2.0d switch graph and G1 diagnostics
  - `54f7564` Scan v2.0d first movement after frame three
  - `f96c1c1` Add v2.0d pre-movement S1 gate
  - `5949daa` Add v2.0d robomimic contract inspection
  - `7c14603` Record v2.0c Can S1 stop results
  - `573611e` Audit v2.0c relative position conventions
  - `26f3fd6` Correct robomimic events for v2.0c
  - `636b31a` List v2.0b pending push commits
  - `107a23c` Record v2.0b robomimic S1 gate results
  - `041dc2d` Count v2.0b grasp predicates separately from primitives
  - `900c7a9` Revise robomimic grasp events for v2.0b
  - `7776f90` Record v2.0 S1 stop results
  - `15add55` Copy v2.0 initial pose samples before state replay
  - `71b7bd9` Replay v2.0 pose samples in demo-specific models
  - `2a1007d` Guard robomimic simulator cleanup in S1
  - `c00535f` Load v2.0 adapter outside QC env package shadowing
  - `4f7e1dc` Implement v2.0 robomimic MH graph workflow
  - `eb57bfa` Record v1.9g graph monotonicity results
  - `1ab2395` Match v1.9g trajectory sampling to v1.9f
  - `a7a1975` Implement v1.9g simplified cube graphs
  - `4e998a4` Record v1.9f QC graph diagnostics
  - `7ddcadb` Restrict v1.9f T ranking states to successes
  - `486b148` Serialize unmatched v1.9f costs as null
  - `ba07e1e` Record cube task success in v1.9f rollouts
  - `4088258` Write v1.9f evaluation summary to file
  - `fab3db3` Fix v1.9f evaluation artifact paths
  - `4cbd490` Add v1.9f checkpoint diagnostics
  - `96db121` Record v1.9e robot-conditioned graph results
  - `18c21ef` Implement v1.9e robot-conditioned layout potentials
  - This report commit is `HEAD` (`Record v2.0f corrected robomimic pose results`); the command below prints its hash.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
