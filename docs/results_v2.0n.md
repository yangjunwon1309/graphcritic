# Graph Critic v2.0n — Square BC action-space × observation-history ablation

Date: 2026-11-18  
Branch: `quasi_develop`; QC fork: `graph-critic`

## Scope and decision

This experiment compares flow BC only, with no critic updates and no critic
selection, across delta versus absolute actions and one-frame versus two-frame
observations. Each condition used seed 0, 100k offline updates, batch 256,
five-action chunks, one action proposal, and evaluation at 50k and 100k on 50
reset seeds. The ten seed-0 better demonstrations listed below were held out
from training sequence starts for every condition.

The action-space effect is large in this short run: delta BC reached 28% at
100k, while both absolute-action conditions reached at most 2%. Two-frame
history raised the delta result at 50k from 12% to 16%, but its 100k result was
18%, below delta one-frame's 28%. These are single-seed results.

The active v2.0m run was R1 (not R2). R1_evalfix was stopped with the
100k/150k checkpoints present; its 150k policy evaluation had completed and
its BC-candidate evaluation was in progress. R2 was never started. From the
earlier diagnostic 5 artifact, ten reset-state BC proposals decoded from
R1's 175k checkpoint had goal-to-current-EEF distance p50 **21.84 mm** and
maximum **47.04 mm**. That diagnostic used the earlier R1 checkpoint, not the
partially completed R1_evalfix run.

## 1. BC success by action space and history

Each percentage is the count of successes among 50 episodes. Since
`eval_bc_also=false`, the unscored one-proposal policy evaluation is the BC
evaluation (N=1).

| Action representation | Observation history | 50k | 100k |
|---|---|---:|---:|
| Delta (7D) | 1 frame (23D) | 6/50 (12%) | **14/50 (28%)** |
| Delta (7D) | 2 frames (46D) | 8/50 (16%) | 9/50 (18%) |
| Absolute pose (10D, normalized) | 1 frame (23D) | 1/50 (2%) | 1/50 (2%) |
| Absolute pose (10D, normalized) | 2 frames (46D) | 1/50 (2%) | 0/50 (0%) |

Training used learning rate `3e-4`, layer normalization, and the same actor
network size as v2.0m. The absolute action is position (3), row-major rotation
6D (6), and gripper (1), normalized per dimension to [-1, 1]. Observations
used the corrected v2.0m relative-pose memmaps. The observation-history flag
can be disabled; for two-frame inputs the first frame is repeated at a
demonstration's first row and the previous/current pair is assembled by row
index during batch creation.

## 2. Held-out action prediction

The same ten better demos were held out for all four conditions:
`demo_1, demo_3, demo_7, demo_17, demo_25, demo_29, demo_47, demo_158,
demo_177, demo_181` (1,630 rows total). At each held-out state, the actor's
first predicted action used fixed noise seed 20261118. For delta policies, the
predicted delta was applied to a reset-to-data state through the OSC controller
to recover an absolute EEF target; for absolute policies, the prediction was
unnormalized and its 6D rotation was reconstructed. Position and rotation
errors compare those targets with the converted data action.

| Condition | Position error p50 / p90 (mm) | Rotation error p50 / p90 (°) | Gripper open/close sign match |
|---|---:|---:|---:|
| Delta, 1 frame | 14.99 / 33.17 | 1.80 / 5.26 | 92.0% |
| Delta, 2 frames | 13.01 / 25.92 | 1.30 / 2.81 | 92.1% |
| Absolute, 1 frame | 17.17 / 32.41 | 2.32 / 5.74 | 92.4% |
| Absolute, 2 frames | 14.87 / 28.33 | 1.75 / 3.51 | 92.1% |

Per-demo position quantiles and all row counts are in
`outputs/robomimic/square_mh/v20n/analysis/{condition}_heldout.json`.

## 3. First-row two-frame input check

For each of 300 demonstrations, the corrected first observation was checked
for finite object fields, relative/world quaternion norms in [0.9, 1.1],
hand-relative position norm no greater than 0.5 m, and first-to-second-frame
world-position change no greater than 5 cm. All 300 passed; no abnormal first
row was flagged. At the first row the history builder supplies exactly
`[obs0, obs0]` (equal in all 300 checks).

| Check | Result |
|---|---:|
| Demonstrations / flagged first rows | 300 / 0 |
| First-to-second-frame world object displacement p50 / p90 / max | 12.725 / 12.725 / 12.725 mm |
| First-row hand-relative position norm p50 / p90 / max | 203.9 / 244.1 / 278.7 mm |
| First-row pair equals `[obs0, obs0]` | 300/300 |

No first-row exclusion was proposed or applied. The per-demonstration block
values and checks are in
`outputs/robomimic/square_mh/v20n/analysis/frame0_history.json`.

## 4. Policy videos

All eight 100k, N=1 videos reached the 400-step limit without success. They
are 256×256 H.264/yuv420p at 20 fps. The renderer returned `uint8` RGB frames
of shape 256×256×3, with `C_CONTIGUOUS=false`; each frame is converted with
`np.ascontiguousarray` before it is written. Rendering used `MUJOCO_GL=egl` and
`PYOPENGL_PLATFORM=egl`. The bundled imageio ffmpeg decoded all videos: 400
frames, 20 seconds each. The host `ffprobe` executable was unavailable, so
stream verification used that bundled ffmpeg decoder.

### Noise diagnosis and correction

The first-render PNG and an extracted frame from the initial MP4 both showed
the noise, so the encoder was not its source. The recorded frame statistics
were `uint8`, 256×256×3, non-contiguous, with pixel range 5–254 for the
diagnostic seed. Converting the frame to contiguous `uint8` did not by itself
remove the noise. The video setup path had created unused QC train/eval
robosuite environments before creating the offscreen render environment;
closing those extra environments afterward still left the renderer noisy.
The video path now restores the actor directly from checkpoint metadata,
creates only the single offscreen render environment, renders the first frame
before opening the writer, and saves that raw frame as PNG. The regenerated
first-frame PNGs are clean agentview images, and the MP4 decode audit passed.
The H.264/yuv420p writer configuration and immediate frame writing remain in
use.

| Condition | Seed | Success | Length | MP4 | First-frame PNG |
|---|---:|---:|---:|---|---|
| Delta, 1 frame | 0 | No | 400 | `outputs/robomimic/square_mh/v20n/videos/delta_1f_100000_seed0.mp4` | `outputs/robomimic/square_mh/v20n/videos/delta_1f_100000_seed0_first_frame.png` |
| Delta, 1 frame | 1 | No | 400 | `outputs/robomimic/square_mh/v20n/videos/delta_1f_100000_seed1.mp4` | `outputs/robomimic/square_mh/v20n/videos/delta_1f_100000_seed1_first_frame.png` |
| Delta, 2 frames | 0 | No | 400 | `outputs/robomimic/square_mh/v20n/videos/delta_2f_100000_seed0.mp4` | `outputs/robomimic/square_mh/v20n/videos/delta_2f_100000_seed0_first_frame.png` |
| Delta, 2 frames | 1 | No | 400 | `outputs/robomimic/square_mh/v20n/videos/delta_2f_100000_seed1.mp4` | `outputs/robomimic/square_mh/v20n/videos/delta_2f_100000_seed1_first_frame.png` |
| Absolute, 1 frame | 0 | No | 400 | `outputs/robomimic/square_mh/v20n/videos/absolute_1f_100000_seed0.mp4` | `outputs/robomimic/square_mh/v20n/videos/absolute_1f_100000_seed0_first_frame.png` |
| Absolute, 1 frame | 1 | No | 400 | `outputs/robomimic/square_mh/v20n/videos/absolute_1f_100000_seed1.mp4` | `outputs/robomimic/square_mh/v20n/videos/absolute_1f_100000_seed1_first_frame.png` |
| Absolute, 2 frames | 0 | No | 400 | `outputs/robomimic/square_mh/v20n/videos/absolute_2f_100000_seed0.mp4` | `outputs/robomimic/square_mh/v20n/videos/absolute_2f_100000_seed0_first_frame.png` |
| Absolute, 2 frames | 1 | No | 400 | `outputs/robomimic/square_mh/v20n/videos/absolute_2f_100000_seed1.mp4` | `outputs/robomimic/square_mh/v20n/videos/absolute_2f_100000_seed1_first_frame.png` |

The matching JSON episode summaries record frame dtype, shape, contiguity,
pixel range, codec, pixel format, resolution, fps, and episode outcome.

## Commits, clean state, and checks

| Repository / stage | Revision | State |
|---|---|---|
| Root, initial implementation | `33c5bcf` — `Implement v2.0n BC action-history ablation` | Clean before the first stages |
| QC, initial BC-only implementation | `02faa7f` — `Add BC-only training and robomimic ablation support` | Clean before the first stages |
| Root, corrected BC-only pytree | `e003475` — `Record BC-only critic pytree fix` | Clean before corrected training |
| QC, corrected BC-only pytree | `a687a0e` — `Preserve critic pytree during BC-only updates` | Clean before corrected training |
| Root, heldout/video implementation and final repair | `68941e8`, `b9a1999`, `2e6297e`, `ded6721`, `13f32cc`, `362b2ca`, `27710aa`, `192177d` | Clean before each stage |
| FQL | `e8cd16e` detached, equal to `origin/master` | Clean |
| DQC | `341c529` on `graph-critic` | Clean |

The first delta/1-frame training attempt stopped on the first update because
the BC-only code changed the critic parameter pytree while the optimizer still
held the original structure. QC was corrected to keep the pytree and apply
zero critic gradients; the retry and remaining training runs completed.
Absolute heldout decoding also needed two corrections: the v2.0m converter
exports `unnormalize_actions` rather than `_decode_absolute`, and the
metadata min/max lists must be converted to arrays. The initial video call
used an unsupported render argument and was corrected to the QC wrapper's
parameterless `render()`. The later noise diagnosis found that the video
setup also created unused train/eval environments before the render
environment. The final video implementation restores the actor without
creating those auxiliary environments and uses a single offscreen renderer.
The corrected implementation and the regenerated raw first-frame PNGs were
committed before this report update.

| Check | Result |
|---|---|
| `py_compile` for the v2.0n implementation | Passed |
| `git diff --check` | Passed before commits |
| Pytest | Not run |
| BC-only critic loss / critic selection | Disabled |
| R2 training | Not started |
| RSS watcher aborts in completed stages | None |

## Memory policy, time, and maximum RSS

Every stage ran in its own user systemd scope, one process at a time. Before
each stage the cap was recalculated as
`min(40% × MemAvailable, 12 GiB)`; observed caps were 4.235–4.300 GiB
(MemAvailable 10.59–10.75 GiB). The one-second recursive psutil watcher
terminated above 80% and recorded an abort JSON; there was no abort in a
completed stage. Stages used `/usr/bin/time -v`, and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`.

| Stage | Wall time | Maximum RSS (KiB) | Exit |
|---|---:|---:|---:|
| Frame-0 audit | 4.06 s | 497,740 | 0 |
| Delta, 1 frame training (successful retry) | 13:11.84 | 2,517,552 | 0 |
| Delta, 2 frames training | 13:57.09 | 2,521,784 | 0 |
| Absolute, 1 frame training | 13:54.11 | 2,518,356 | 0 |
| Absolute, 2 frames training | 14:34.33 | 2,531,532 | 0 |
| Delta, 1 frame heldout prediction | 24.25 s | 2,368,876 | 0 |
| Delta, 2 frames heldout prediction | 23.25 s | 2,366,864 | 0 |
| Absolute, 1 frame heldout prediction (successful retry) | 21.21 s | 2,109,964 | 0 |
| Absolute, 2 frames heldout prediction | 21.25 s | 2,124,492 | 0 |
| Each final video, 8 single-renderer processes | 18.14–19.16 s | 1,836,228–1,842,900 | 0 |
| Final video decode audit, bundled ffmpeg | 1.04 s | 29,900 | 0 |
| Summary aggregation | 1.04 s | 15,132 | 0 |

Implementation retries were retained under `outputs/robomimic/square_mh/v20n/logs/`: the first delta/1-frame train attempt (27.31 s, 2,153,732 KiB), the two failed absolute/1-frame heldout attempts (20.23 s / 2,115,496 KiB and 20.21 s / 2,109,968 KiB), and the first video call using an unsupported render argument (13.11 s, 2,040,196 KiB). The first complete eight-video set used the same noisy renderer and is superseded; after removing auxiliary environment creation, all eight were regenerated and decoded successfully. The host-ffprobe check exited because `ffprobe` was absent; the bundled ffmpeg decode audit then passed.

## Artifacts and reproduction

- Run commands: [RUN_v2.0n.md](RUN_v2.0n.md)
- Training runs/checkpoints: `outputs/robomimic/square_mh/v20n/runs/{delta_1f,delta_2f,absolute_1f,absolute_2f}/`
- Frame-0 audit and heldout prediction: `outputs/robomimic/square_mh/v20n/analysis/`
- Videos, first-frame PNGs, JSON results, and final decode audit: `outputs/robomimic/square_mh/v20n/videos/` and `logs/video_decode_audit_single_env.time.log`
- Per-stage timing, caps, and abort records: `outputs/robomimic/square_mh/v20n/logs/`

## push 명령

Push는 실행하지 않았다. Push 순서는 QC, FQL, DQC, root다.

- QC (`graph-critic`) pending commits:

- a687a0e Preserve critic pytree during BC-only updates
- 02faa7f Add BC-only training and robomimic ablation support
- f76020c Load reconstructed v2.0m observations by memmap
- d8b9649 Canonicalize v2.0m relative quaternion inputs
- a95c4c0 Use composite arm controller for v2.0m
- d82355c Add v2.0m absolute actions and observation history
- bdb8cc7 Add graph contrast pair critic training
- 2344dc3 Add graph-advantage BC weights for v2.0g
- 66eb7f7 Add v2.0 robomimic BC evaluation and target checks

- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits:

- 192177d Document v2.0n first-frame video outputs
- 27710aa Render v2.0n videos without auxiliary environments
- 362b2ca Close unused v2.0n render environments
- 13f32cc Save v2.0n raw first render frames
- 70af890 Report v2.0n Square BC action-history ablation
- ded6721 Use wrapper render API for v2.0n videos
- 2e6297e Cast v2.0n absolute ranges to arrays
- b9a1999 Fix v2.0n absolute heldout action decoding
- 68941e8 Fix v2.0n run discovery paths
- e003475 Record BC-only critic pytree fix
- 33c5bcf Implement v2.0n BC action-history ablation
- 0147f43 Report only reachable v2.0m history rows as active
- 69b5c10 Strengthen v2.0m observation order test
- 68abc56 Reconstruct v2.0m relative pose consistently
- fe4dc75 Align v2.0m quaternion inputs across train and eval
- a541279 Separate v2.0m reset-frame history diagnostics
- ebc131d Separate v2.0m observation field discrepancies
- 88f4615 Measure v2.0m state observation alignment
- 0932e38 Compare simulator replay histories for v2.0m
- 6b4787a Locate v2.0m observation history mismatches
- b92edd2 Use revised v2.0m action restoration helper
- f3a2d09 Report effective v2.0m controller settings
- b19cd8b Add v2.0m evaluation path diagnostics
- 7d3635e Run v2.0m training with offline W&B
- a5f2f8c Document v2.0m resumed training and eval
- a7fc0c8 Add revised v2.0m action equivalence gate
- b0d748d Record v2.0m absolute action replay gate
- 31545fa Allow smaller v2.0m nested candidate pools
- bba1d18 Add v2.0m delta replay failure diagnostic
- 51fcfb8 Initialize robomimic observations in v2.0m conversion
- 4f3aba2 Fix v2.0m controller lookup
- ae6e08a Implement v2.0m absolute pose action conversion
- f6dda60 Record corrected v2.0l policy videos
- ef39bd7 Render v2.0l video panels sequentially
- 66c6ce9 Capture v2.0l EGL frames before encoder startup
- b8f61ef Fix v2.0l video audit image comparison
- 6781563 Add v2.0l MP4 frame audit
- 568fddc Fix v2.0l video frame encoding
- 8e9f468 Record v2.0l Square AWR and video results
- f48d969 Pass v2.0l H.264 preset to ffmpeg
- 2401337 Fix v2.0l video evaluator invocation
- 9e83286 Implement v2.0l Square AWR and policy videos
- debedd6 Record v2.0k contrast-pair results
- b9ff075 Filter unreachable v2.0k contrast nodes
- 7b3a27a Implement v2.0k neighbor action contrasts
- 4d488b6 Correct v2.0j same-state grasp comparison
- 5f3c7af Keep only v2.0j A1 rollout summaries
- b69fdd8 Compare v2.0j choices at shared reset states
- 255d52f Record v2.0j early-grasp analysis
- 8255ec6 Record v2.0j chunk close onset offsets
- eb39849 Use bench interpreter for v2.0j stages
- b173638 Add v2.0j early-grasp analysis
- 22a8c04 List v2.0i report commit for push
- 61bf75a Record v2.0i stitching and failure analysis
- fc27f8b Fix v2.0i pooled head disagreement indexing
- 9280d04 Record pooled v2.0i rollout diagnostics
- f23e5e3 Fix v2.0i grasp phase threshold from observed data
- a110610 Add v2.0i stitching data and failure analysis
- 5278436 Record v2.0h candidate-count sweep results
- b3c02eb Score only requested v2.0h candidate prefixes
- 9a800db Add v2.0h nested candidate-count evaluation
- 3204b4e List v2.0g pending push commits
- fbaec2d Record v2.0g graph advantage and Square results
- c170078 Implement v2.0g weighted BC and Square settling
- 30f3957 Record v2.0f corrected robomimic pose results
- 87ca7be Collect v2.0f final success lengths
- 08cace2 Align v2.0f targets with QC chunk validity
- 6911a11 Handle empty v2.0f G1 source sets
- 065382d Mask held-out v2.0f graph targets correctly
- 49daf80 Read v2.0f pose from wrapped robosuite simulator
- 0a6ca3c Initialize robomimic observations in v2.0f pose audit
- 0c4a4f8 Implement v2.0f corrected robomimic pose workflow
- c93337b Record v2.0e reset and movement gate results
- e9172dc Fix v2.0e QC import path
- 8c0f6cd Add v2.0e robomimic reset movement diagnostics
- a7d911f Record v2.0d robomimic switch gate results
- 62dccf5 Use direct potential for v2.0d pre-move G1 states
- 7966b15 Build v2.0d switch graph and G1 diagnostics
- 54f7564 Scan v2.0d first movement after frame three
- f96c1c1 Add v2.0d pre-movement S1 gate
- 5949daa Add v2.0d robomimic contract inspection
- 7c14603 Record v2.0c Can S1 stop results
- 573611e Audit v2.0c relative position conventions
- 26f3fd6 Correct robomimic events for v2.0c
- 636b31a List v2.0b pending push commits
- 107a23c Record v2.0b robomimic S1 gate results
- 041dc2d Count v2.0b grasp predicates separately from primitives
- 900c7a9 Revise robomimic grasp events for v2.0b
- 7776f90 Record v2.0 S1 stop results
- 15add55 Copy v2.0 initial pose samples before state replay
- 71b7bd9 Replay v2.0 pose samples in demo-specific models
- 2a1007d Guard robomimic simulator cleanup in S1
- c00535f Load v2.0 adapter outside QC env package shadowing
- 4f7e1dc Implement v2.0 robomimic MH graph workflow
- eb57bfa Record v1.9g graph monotonicity results
- 1ab2395 Match v1.9g trajectory sampling to v1.9f
- a7a1975 Implement v1.9g simplified cube graphs
- 4e998a4 Record v1.9f QC graph diagnostics
- 7ddcadb Restrict v1.9f T ranking states to successes
- 486b148 Serialize unmatched v1.9f costs as null
- ba07e1e Record cube task success in v1.9f rollouts
- 4088258 Write v1.9f evaluation summary to file
- fab3db3 Fix v1.9f evaluation artifact paths
- 4cbd490 Add v1.9f checkpoint diagnostics
- 96db121 Record v1.9e robot-conditioned graph results
- 18c21ef Implement v1.9e robot-conditioned layout potentials

The report commit is current `HEAD`; its hash and title appear in the root command output when run.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
