# Graph Critic v2.0o — Can/Square QC and DQC comparison

Date: 2026-11-19
Branch: `quasi_develop`; QC and DQC forks: `graph-critic`

## Scope after the run-plan change

The QC checkpoint replay was stopped when instructed. Forty-four completed
checkpoint JSONs were retained: all 12 checkpoints each for Can TD, Can graph,
and Square TD, plus Square graph through 200k. The Square graph 225k stage was
interrupted before writing its JSON; its log records N=1 for 50 episodes and
N=4 through episode 5. No later QC checkpoint was evaluated. No QC paired
evaluation was run.

Only the four DQC trainings were run, in order: Can TD, Can graph+AWR, Square
TD, Square graph+AWR. Each used 300k updates, evaluations every 50k from 50k
through 300k, N=4, 50 episodes, and reset seeds 0–49. No separate DQC paired
evaluation was run. QC comparison values below come from already completed
same-step v2.0o evaluations; for Square graph 250k and 300k, the existing
v2.0l N=4 evaluations were used. No QC result was rerun for this report.

## Commits, clean starts, and checks

| Repository | Revision at DQC stage starts | State |
|---|---|---|
| Root | `91d1809` (`quasi_develop`; revised runbook) | Clean before each stage |
| QC | `a687a0e` (`graph-critic`) | Clean before each stage |
| FQL | `e8cd16e` (detached, equal to `origin/master`) | Clean before each stage |
| DQC | `8aa386d` (`graph-critic`) | Clean before each stage |

The stopped QC replay and DQC target preparation began earlier at root
`6645c64`; all four repositories were clean at those stage starts. Each of the
four DQC training logs records clean-start snapshots for all four repositories
at root `91d1809`. No source changes were made in QC, FQL, or DQC for this
continuation; the DQC v2.0o implementation and root workflow were already
committed. The only pre-training source tree change was the root runbook update
in `91d1809` to record the stopped-QC and DQC-only schedule.

| Check | Result |
|---|---|
| Root `tests/test_v20o.py` | 1 passed |
| DQC `tests/test_v20o_robomimic.py` | 5 passed |
| `py_compile`, `bash -n`, `git diff --check` | Passed before the experiment stages |
| DQC target/data row order and content hashes | Passed; manifests checked before training |
| RSS watcher aborts in completed DQC runs | None |

The tests and static checks were run for the committed implementation before
these training stages; the runbook-only update did not change executable code.

## Training settings and target provenance

All DQC runs used seed 0, batch 256, learning rate `3e-4`, discount `0.995`,
300k updates, evaluation and checkpoint intervals of 50k, 50 reset seeds, and
N=4 only. DQC defaults were actor/critic MLPs 1024×4, layer normalization,
two Q heads with mean aggregation, 10 flow steps, `tau=0.005`,
`kappa_d=0.5`, `kappa_b=0.9`, expectile action distillation, and quantile value
backup.

TD used policy chunks `h_a=5`, critic horizon `h=25`, the chunk critic,
partial critic distillation, and value. Graph+AWR used direct h=5 action
critic targets, disabled the h=25 critic path, and used the existing
unnormalized graph-advantage weights for actor BC. DQC evaluation curves below
are N=4 only; no DQC N=1/BC-candidate curve was requested or produced.

| Task | Rows / valid / loss-mask rows | Graph hash | AWR weight SHA256 | Target gamma |
|---|---:|---|---|---:|
| Can | 62,756 / 60,348 / 59,183 | `4328398fb3bd2e592d46a1dbc9ea8eda373b9c774c074cb517947cd30b520222` | `aeb8c1a0d9c5b97af8c1517763d22d9a62975b917cb0fcc2be663260be37820e` | 0.995 |
| Square | 80,731 / 78,320 / 76,770 | `a79eae6ef2e67c3ef72ec7138774386034e05f375e8e9882d0c9f82fef2eccd9` | `4e2e8b511406a28a03ae28d33d2dcd726eabcf32f65bcbd40cead47ab08be9d4` | 0.995 |

DQC graph targets preserve QC row order, validity, and loss masks. The complete
observation, action, target, and weight hashes are in each task's
`dqc/prepare.json` and `dqc/graph_targets.json`.

## DQC N=4 training curves

Success rates are successes out of 50 reset seeds. The last-three mean is the
arithmetic mean at 200k, 250k, and 300k. AUC is trapezoidal and normalized over
50k–300k using the six listed checkpoints.

| Task / method | Success at 50k / 100k / 150k / 200k / 250k / 300k | Last 3 mean | Maximum @ step | AUC | Training time |
|---|---|---:|---|---:|---:|
| Can DQC TD | 11/50 (22%) / 17/50 (34%) / 9/50 (18%) / 13/50 (26%) / 13/50 (26%) / 13/50 (26%) | 26.0% | 34% @ 100k | 0.256 | 43:00.94 |
| Can DQC graph+AWR | 40/50 (80%) / 47/50 (94%) / 45/50 (90%) / 45/50 (90%) / 48/50 (96%) / 44/50 (88%) | 91.3% | 96% @ 250k | 0.908 | 25:55.78 |
| Square DQC TD | 4/50 (8%) / 17/50 (34%) / 15/50 (30%) / 10/50 (20%) / 11/50 (22%) / 18/50 (36%) | 26.0% | 36% @ 300k | 0.256 | 49:48.41 |
| Square DQC graph+AWR | 26/50 (52%) / 31/50 (62%) / 37/50 (74%) / 33/50 (66%) / 25/50 (50%) / 28/50 (56%) | 57.3% | 74% @ 150k | 0.612 | 34:22.82 |

## QC same-step reference curves

These are N=4 success rates on the same 50 reset seeds. The values are
reference observations from existing checkpoints, not paired evaluations
performed in this continuation.

| Task / QC method | 50k / 100k / 150k / 200k / 250k / 300k |
|---|---|
| Can QC TD | 25/50 (50%) / 28/50 (56%) / 39/50 (78%) / 46/50 (92%) / 47/50 (94%) / 46/50 (92%) |
| Can QC graph+AWR | 42/50 (84%) / 44/50 (88%) / 45/50 (90%) / 46/50 (92%) / 49/50 (98%) / 44/50 (88%) |
| Square QC TD | 5/50 (10%) / 3/50 (6%) / 7/50 (14%) / 9/50 (18%) / 16/50 (32%) / 14/50 (28%) |
| Square QC graph+AWR | 5/50 (10%) / 13/50 (26%) / 18/50 (36%) / 32/50 (64%) / 29/50 (58%) / 23/50 (46%) |

| QC reference row | Source for the six checkpoints |
|---|---|
| Can QC TD | `outputs/robomimic/can_mh/v20o/qc/td/step_<step>.json` for all six |
| Can QC graph+AWR | `outputs/robomimic/can_mh/v20o/qc/graph/step_<step>.json` for all six |
| Square QC TD | `outputs/robomimic/square_mh/v20o/qc/td/step_<step>.json` for all six |
| Square QC graph+AWR | v2.0o `qc/graph/step_<step>.json` for 50k–200k; v2.0l `outputs/robomimic/square_mh/v20l/eval/awr_step_250000.json` and `awr_step_300000.json` for 250k and 300k |

The Square graph 225k QC replay was interrupted, but it is outside the
50k-spaced comparison checkpoints listed above. It produced no result JSON.

## Stage timing and memory

Each DQC run was a separate process in a user systemd scope, launched by
`experiments/v20o_run_stage.sh` with `.pixi/envs/bench/bin/python` and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Immediately before each stage, the runner
recomputed `MemoryMax=min(40% × MemAvailable, 12 GiB)`. A one-second recursive
psutil watcher stopped a stage above 80% of its cap and wrote an abort JSON.
All four DQC processes completed with exit 0 and no RSS abort.

| Stage | MemoryMax | Wall time | Maximum RSS | Exit |
|---|---:|---:|---:|---:|
| Can DQC TD | 4,532,148,633 B | 43:00.94 | 2,909,692 KiB | 0 |
| Can DQC graph+AWR | 4,517,054,054 B | 25:55.78 | 2,712,316 KiB | 0 |
| Square DQC TD | 4,532,038,860 B | 49:48.41 | 2,931,468 KiB | 0 |
| Square DQC graph+AWR | 4,502,287,155 B | 34:22.82 | 2,735,380 KiB | 0 |
| Stopped QC Square graph 225k partial stage | 4,494,776,729 B | 7:43 elapsed at stop | N/A: interrupted before `/usr/bin/time -v` footer | SIGTERM by revised instruction |

The stopped QC stage log is retained. Its progress reached the end of the 50
N=1 episodes and six N=4 episodes; since the evaluator writes JSON only after
both candidate-count batches finish, no partial result file was created.

## Artifacts

- DQC run curves: `outputs/robomimic/{can,square}_mh/v20o/runs/DQC_{td,graph}/seed0/` (`eval.csv`)
- DQC checkpoints and stage logs: the same run directories and
  `outputs/robomimic/{can,square}_mh/v20o/logs/`
- DQC graph target manifests and arrays:
  `outputs/robomimic/{can,square}_mh/v20o/dqc/`
- Completed QC reevaluation JSONs: `outputs/robomimic/{can,square}_mh/v20o/qc/`
- QC interruption record and partial stage log:
  `outputs/robomimic/square_mh/v20o/logs/qc_reevaluation_stop.json` and
  `qc-square-graph-225000.time.log`
- Reproduction commands and revised schedule: [RUN_v2.0o.md](RUN_v2.0o.md)

## push 명령

Push는 하지 않았다. 저장소별 현재 pending 목록과 복사 실행 명령은 다음과 같다. 이 보고서 커밋은 자신을 문서 안에 해시로 기록할 수 없으므로, root의 현재 HEAD 커밋으로 포함되며 아래 `git log` 명령으로 해시와 제목을 확인할 수 있다.

### QC (`graph-critic`)
Pending commits:

- `a687a0e` Preserve critic pytree during BC-only updates
- `02faa7f` Add BC-only training and robomimic ablation support
- `f76020c` Load reconstructed v2.0m observations by memmap
- `d8b9649` Canonicalize v2.0m relative quaternion inputs
- `a95c4c0` Use composite arm controller for v2.0m
- `d82355c` Add v2.0m absolute actions and observation history
- `bdb8cc7` Add graph contrast pair critic training
- `2344dc3` Add graph-advantage BC weights for v2.0g
- `66eb7f7` Add v2.0 robomimic BC evaluation and target checks

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
```

### FQL (`master`)
변경 없음; detached HEAD는 `origin/master`와 같다.

```bash
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
```

### DQC (`graph-critic`)
Pending commits:

- `8aa386d` Add robomimic v2.0o DQC support

```bash
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
```

### Root (`quasi_develop`)
Pending commits:

- `91d1809` Update v2.0o runbook for DQC-only schedule
- `6645c64` Implement v2.0o robomimic DQC workflow
- `1d8ae32` Document v2.0n renderer noise fix
- `192177d` Document v2.0n first-frame video outputs
- `27710aa` Render v2.0n videos without auxiliary environments
- `362b2ca` Close unused v2.0n render environments
- `13f32cc` Save v2.0n raw first render frames
- `70af890` Report v2.0n Square BC action-history ablation
- `ded6721` Use wrapper render API for v2.0n videos
- `2e6297e` Cast v2.0n absolute ranges to arrays
- `b9a1999` Fix v2.0n absolute heldout action decoding
- `68941e8` Fix v2.0n run discovery paths
- `e003475` Record BC-only critic pytree fix
- `33c5bcf` Implement v2.0n BC action-history ablation
- `0147f43` Report only reachable v2.0m history rows as active
- `69b5c10` Strengthen v2.0m observation order test
- `68abc56` Reconstruct v2.0m relative pose consistently
- `fe4dc75` Align v2.0m quaternion inputs across train and eval
- `a541279` Separate v2.0m reset-frame history diagnostics
- `ebc131d` Separate v2.0m observation field discrepancies
- `88f4615` Measure v2.0m state observation alignment
- `0932e38` Compare simulator replay histories for v2.0m
- `6b4787a` Locate v2.0m observation history mismatches
- `b92edd2` Use revised v2.0m action restoration helper
- `f3a2d09` Report effective v2.0m controller settings
- `b19cd8b` Add v2.0m evaluation path diagnostics
- `7d3635e` Run v2.0m training with offline W&B
- `a5f2f8c` Document v2.0m resumed training and eval
- `a7fc0c8` Add revised v2.0m action equivalence gate
- `b0d748d` Record v2.0m absolute action replay gate
- `31545fa` Allow smaller v2.0m nested candidate pools
- `bba1d18` Add v2.0m delta replay failure diagnostic
- `51fcfb8` Initialize robomimic observations in v2.0m conversion
- `4f3aba2` Fix v2.0m controller lookup
- `ae6e08a` Implement v2.0m absolute pose action conversion
- `f6dda60` Record corrected v2.0l policy videos
- `ef39bd7` Render v2.0l video panels sequentially
- `66c6ce9` Capture v2.0l EGL frames before encoder startup
- `b8f61ef` Fix v2.0l video audit image comparison
- `6781563` Add v2.0l MP4 frame audit
- `568fddc` Fix v2.0l video frame encoding
- `8e9f468` Record v2.0l Square AWR and video results
- `f48d969` Pass v2.0l H.264 preset to ffmpeg
- `2401337` Fix v2.0l video evaluator invocation
- `9e83286` Implement v2.0l Square AWR and policy videos
- `debedd6` Record v2.0k contrast-pair results
- `b9ff075` Filter unreachable v2.0k contrast nodes
- `7b3a27a` Implement v2.0k neighbor action contrasts
- `4d488b6` Correct v2.0j same-state grasp comparison
- `5f3c7af` Keep only v2.0j A1 rollout summaries
- `b69fdd8` Compare v2.0j choices at shared reset states
- `255d52f` Record v2.0j early-grasp analysis
- `8255ec6` Record v2.0j chunk close onset offsets
- `eb39849` Use bench interpreter for v2.0j stages
- `b173638` Add v2.0j early-grasp analysis
- `22a8c04` List v2.0i report commit for push
- `61bf75a` Record v2.0i stitching and failure analysis
- `fc27f8b` Fix v2.0i pooled head disagreement indexing
- `9280d04` Record pooled v2.0i rollout diagnostics
- `f23e5e3` Fix v2.0i grasp phase threshold from observed data
- `a110610` Add v2.0i stitching data and failure analysis
- `5278436` Record v2.0h candidate-count sweep results
- `b3c02eb` Score only requested v2.0h candidate prefixes
- `9a800db` Add v2.0h nested candidate-count evaluation
- `3204b4e` List v2.0g pending push commits
- `fbaec2d` Record v2.0g graph advantage and Square results
- `c170078` Implement v2.0g weighted BC and Square settling
- `30f3957` Record v2.0f corrected robomimic pose results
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

```bash
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
