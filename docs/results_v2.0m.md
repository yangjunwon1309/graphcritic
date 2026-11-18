# Graph Critic v2.0m — Square absolute pose actions and two-frame history

Date: 2026-11-18
Branch: `quasi_develop`; QC fork: `graph-critic`

## Decision summary

The absolute-action replay gate failed. The converted actions replayed
successfully in 259/300 demonstrations (86.33%), below the 95% requirement.
Final object position error was 2.58 mm p50, 107.85 mm p90, and 391.57 mm
maximum; the p90 exceeded the 10 mm limit. Per the stop gate, no v2.0m R1/R2
training or nested checkpoint evaluation was started. No graph targets or AWR
weights were regenerated.

The normalized absolute action array has the same 80,731-row QC observation
ordering as the v2.0g graph targets and v2.0l AWR weights. Its observation
content hash matches the v2.0l metadata exactly. A diagnostic replayed the
original delta actions for the 41 demos that failed absolute replay: 34 also
failed under original delta playback, while 7 succeeded. Thus the observed
replay mismatch was not limited to the 6D/absolute encoding; those seven paired
cases also differed between the tested delta and absolute playback paths.

## Dataset and conversion verification

Dataset: robomimic v0.1 Square MH low_dim, 300 demonstrations,
80,731 transition rows, SHA256
`da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d`.
Installed versions were robosuite 1.5.1, robomimic 0.4.0, and MuJoCo 3.3.1.
The data `env_args` also specifies robosuite 1.5.1.

The conversion follows Diffusion Policy's robomimic converter: at each saved
state, the recorded seven-dimensional delta action is passed through the
original OSC controller and its `goal_pos` and `goal_ori` are read. Rotation
uses the row-major first two matrix rows (Diffusion Policy / PyTorch3D
rotation-6D convention). The 10D action is `[world position (3), rotation-6D
(6), gripper (1)]`; bounds are the converted dataset's per-dimension min/max.
The environment input is decoded to position + axis-angle + gripper.

| Verification | Result | Gate |
|---|---:|---|
| Converted transitions | 80,731; float32, 10D | Pass |
| QC observation rows / dimension | 80,731 / 23 | Pass |
| QC observation content hash | `7a4e9bc28294572776f24ab6cd749c167d2c65a76765abf8cf84a08a00da4d6c` | Matches v2.0l AWR metadata |
| Normalized action content SHA256 | `a177a454747b45c657711861aba80fb698f0924495414e8137fdb010d48b7561` | Recorded |
| Raw action content SHA256 | `a23f9282a17aa7b06d319445e3bf9904208dce613556f5ed46ba69c21397978a` | Recorded |
| Controller configuration for replay | `OSC_POSE`, `input_type=absolute`, `input_ref_frame=world`, `control_delta=false` | Confirmed from live controller |

For robosuite 1.5.1, `input_type` is the consumed controller key. The older
`control_delta=false` metadata key is also set for compatibility with the
Diffusion Policy converter convention.

| Absolute replay check | Result | Required |
|---|---:|---:|
| Successful demonstrations | 259/300 (86.33%) | ≥95% |
| Final object position error p50 | 2.579 mm | — |
| Final object position error p90 | 107.846 mm | <10 mm |
| Final object position error maximum | 391.566 mm | — |
| Overall conversion gate | **Fail** | Both conditions |

Final object position is compared with `next_obs/object[7:10]` on the last
transition. Success is recorded if a positive reward or environment success
signal occurs during the replay.

The paired delta diagnostic used the 41 absolute-replay failures. Only 7
succeeded with the original delta actions; their demos were 79, 109, 123, 145,
149, 162, and 228. The remaining 34 also failed delta playback. Across those
41 original-delta replays, final error p50/p90 was 110.46/358.32 mm. This
diagnostic does not identify the cause of every trajectory discrepancy, but
it shows that the failure set is not explained only by the action encoding.

## Two-frame history and QC changes

QC accepts an optional read-only memmapped absolute-action array and validates
its dataset ID, row count, action hash, and unchanged observation hash. The
robomimic evaluation wrapper decodes normalized rotation-6D actions to
axis-angle and optionally returns `[obs_(t-1), obs_t]`. The training dataset
constructs the same two-frame input at batch time by indexing the previous
row; it does not store a duplicated observation array. At a demonstration's
first row, the current observation is repeated. The history flag defaults off
and preserves the original batch values and dimensions.

| Check | Result |
|---|---|
| `tests/test_v20m.py` | 5 passed; one upstream pytest deprecation warning |
| `py_compile` for converter, evaluator, QC paths, and test | Passed |
| `git diff --check` | Passed before commits |
| Training / checkpoint changes | None |

## Commits, clean state, memory, and timing

All canonical conversion and replay stages began with root, QC, FQL, and DQC
worktrees clean. The final conversion used root `51fcfb8` and QC `a95c4c0`; the
absolute replay used the same revisions; the delta diagnostic used root
`bba1d18` and QC `a95c4c0`. Final tests and compilation used root `31545fa` and
QC `a95c4c0`. FQL remained clean and detached at
`e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`; DQC
remained clean at `341c52956ac445238cf95d71817451c4531efd7e`. No RSS watcher
abort was recorded.

Each stage used a separate process in a user systemd scope. `MemoryMax` was
recomputed as `min(40% × MemAvailable, 12 GiB)`; the one-second psutil watcher
stopped a process above 80% and wrote an abort JSON. `XLA_PYTHON_CLIENT_PREALLOCATE=false`
was set, and every command was measured with `/usr/bin/time -v`.

| Stage / attempt | Root revision | MemoryMax | Wall time | Maximum RSS | Result |
|---|---|---:|---:|---:|---|
| Initial converter controller lookup | `ae6e08a` | 4,602,825,932 B | 5.06 s | 1,120,360 KiB | Failed before conversion; controller property path corrected |
| Converter observation-utils initialization | `4f3aba2` | 4,585,560,473 B | 5.06 s | 1,120,040 KiB | Failed before conversion; obs utils initialization added |
| Final absolute-action conversion | `51fcfb8` | 4,607,048,089 B | 1:07.45 | 1,125,248 KiB | 80,731 rows written |
| Absolute-action replay gate | `51fcfb8` | 4,603,063,500 B | 17:39.75 | 1,114,412 KiB | Gate failed |
| Original-delta replay on 41 failed demos | `bba1d18` | 4,604,195,635 B | 3:15.07 | 1,110,760 KiB | Diagnostic completed |
| Final `py_compile` | `31545fa` | 4,578,140,160 B | 1.04 s | 15,764 KiB | Passed |
| Final v2.0m tests | `31545fa` | 4,591,363,686 B | 2.05 s | 184,264 KiB | 5 passed |

No R1/R2 learning curves, BC candidate curves, nested N results, or paired
policy evaluations exist for v2.0m because the conversion gate stopped the
workflow.

Artifacts: [converted actions and metadata](../outputs/robomimic/square_mh/v20m/actions/),
[absolute replay validation](../outputs/robomimic/square_mh/v20m/action_replay_validation.json),
[delta failure diagnostic](../outputs/robomimic/square_mh/v20m/delta_failure_diagnostic.json),
and [runbook](RUN_v2.0m.md).

## push 명령

- QC (`graph-critic`) commits pending push:
  `a95c4c0 Use composite arm controller for v2.0m`; `d82355c Add v2.0m absolute actions and observation history`; `bdb8cc7 Add graph contrast pair critic training`; `2344dc3 Add graph-advantage BC weights for v2.0g`; `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) commits pending push, newest first:
  `31545fa Allow smaller v2.0m nested candidate pools`; `bba1d18 Add v2.0m delta replay failure diagnostic`; `51fcfb8 Initialize robomimic observations in v2.0m conversion`; `4f3aba2 Fix v2.0m controller lookup`; `ae6e08a Implement v2.0m absolute pose action conversion`; `f6dda60 Record corrected v2.0l policy videos`; `ef39bd7 Render v2.0l video panels sequentially`; `66c6ce9 Capture v2.0l EGL frames before encoder startup`; `b8f61ef Fix v2.0l video audit image comparison`; `6781563 Add v2.0l MP4 frame audit`; `568fddc Fix v2.0l video frame encoding`; `8e9f468 Record v2.0l Square AWR and video results`; `f48d969 Pass v2.0l H.264 preset to ffmpeg`; `2401337 Fix v2.0l video evaluator invocation`; `9e83286 Implement v2.0l Square AWR and policy videos`; `debedd6 Record v2.0k contrast-pair results`; `b9ff075 Filter unreachable v2.0k contrast nodes`; `7b3a27a Implement v2.0k neighbor action contrasts`; `4d488b6 Correct v2.0j same-state grasp comparison`; `5f3c7af Keep only v2.0j A1 rollout summaries`; `b69fdd8 Compare v2.0j choices at shared reset states`; `255d52f Record v2.0j early-grasp analysis`; `8255ec6 Record v2.0j chunk close onset offsets`; `eb39849 Use bench interpreter for v2.0j stages`; `b173638 Add v2.0j early-grasp analysis`; `22a8c04 List v2.0i report commit for push`; `61bf75a Record v2.0i stitching and failure analysis`; `fc27f8b Fix v2.0i pooled head disagreement indexing`; `9280d04 Record pooled v2.0i rollout diagnostics`; `f23e5e3 Fix v2.0i grasp phase threshold from observed data`; `a110610 Add v2.0i stitching data and failure analysis`; `5278436 Record v2.0h candidate-count sweep results`; `b3c02eb Score only requested v2.0h candidate prefixes`; `9a800db Add v2.0h nested candidate-count evaluation`; `3204b4e List v2.0g pending push commits`; `fbaec2d Record v2.0g graph advantage and Square results`; `c170078 Implement v2.0g weighted BC and Square settling`; `30f3957 Record v2.0f corrected robomimic pose results`; `87ca7be Collect v2.0f final success lengths`; `08cace2 Align v2.0f targets with QC chunk validity`; `6911a11 Handle empty v2.0f G1 source sets`; `065382d Mask held-out v2.0f graph targets correctly`; `49daf80 Read v2.0f pose from wrapped robosuite simulator`; `0a6ca3c Initialize robomimic observations in v2.0f pose audit`; `0c4a4f8 Implement v2.0f corrected robomimic pose workflow`; `c93337b Record v2.0e reset and movement gate results`; `e9172dc Fix v2.0e QC import path`; `8c0f6cd Add v2.0e robomimic reset movement diagnostics`; `a7d911f Record v2.0d robomimic switch gate results`; `62dccf5 Use direct potential for v2.0d pre-move G1 states`; `7966b15 Build v2.0d switch graph and G1 diagnostics`; `54f7564 Scan v2.0d first movement after frame three`; `f96c1c1 Add v2.0d pre-movement S1 gate`; `5949daa Add v2.0d robomimic contract inspection`; `7c14603 Record v2.0c Can S1 stop results`; `573611e Audit v2.0c relative position conventions`; `26f3fd6 Correct robomimic events for v2.0c`; `636b31a List v2.0b pending push commits`; `107a23c Record v2.0b robomimic S1 gate results`; `041dc2d Count v2.0b grasp predicates separately from primitives`; `900c7a9 Revise robomimic grasp events for v2.0b`; `7776f90 Record v2.0 S1 stop results`; `15add55 Copy v2.0 initial pose samples before state replay`; `71b7bd9 Replay v2.0 pose samples in demo-specific models`; `2a1007d Guard robomimic simulator cleanup in S1`; `c00535f Load v2.0 adapter outside QC env package shadowing`; `4f7e1dc Implement v2.0 robomimic MH graph workflow`; `eb57bfa Record v1.9g graph monotonicity results`; `1ab2395 Match v1.9g trajectory sampling to v1.9f`; `a7a1975 Implement v1.9g simplified cube graphs`; `4e998a4 Record v1.9f QC graph diagnostics`; `7ddcadb Restrict v1.9f T ranking states to successes`; `486b148 Serialize unmatched v1.9f costs as null`; `ba07e1e Record cube task success in v1.9f rollouts`; `4088258 Write v1.9f evaluation summary to file`; `fab3db3 Fix v1.9f evaluation artifact paths`; `4cbd490 Add v1.9f checkpoint diagnostics`; `96db121 Record v1.9e robot-conditioned graph results`; `18c21ef Implement v1.9e robot-conditioned layout potentials`; `a95c4c0 Use composite arm controller for v2.0m`; `d82355c Add v2.0m absolute actions and observation history`; `bdb8cc7 Add graph contrast pair critic training`; `2344dc3 Add graph-advantage BC weights for v2.0g`; `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`. This report/runbook commit is current `HEAD` and is included by the command below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
