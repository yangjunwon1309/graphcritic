Dataset: OGBench cube-double-play 표준 데이터(100만), singletask task 1.

# Graph Critic v1.9g — simplified cube layout graph monotonicity check

Date: 2026-11-15  
Branch: `quasi_develop`; QC / DQC fork branches: `graph-critic`

## Decision summary

Neither robot-time variant passed the requested monotonicity gate, so QC
training was not started. V1 had median episode Spearman `+0.132` and positive
approach ΔC on `46.95%` of chunks. V2 had median Spearman `+0.044` and positive
approach ΔC on `40.04%`. The required limits are Spearman `≤−0.5` and approach
increase `≤25%`.

Both variants also showed rising mean C during approach (`+8.90` for V1 and
`+7.71` for V2 per five-step chunk). Transport mean ΔC was negative for both.
V2 improved on the v1.9e approach increase fraction (`40.04%` versus `47.56%`),
but neither variant met either full gate. The prescribed decision is:
**cube 실험 종료, robomimic으로 이동**.

## Commits, clean state, and checks

| Stage | Root execution commit | QC execution commit | `git_dirty` at start |
|---|---|---|---|
| Layout, potentials, graphs, targets, validation, first trajectory calculations | `a7a1975` | `f12e624ff62a23c77366e751832361fe8a017f79` | `false` in root, QC, FQL, DQC |
| Corrected v1.9f-matched trajectory sampling and final C(t) results | `1ab2395` | unchanged | `false` in root, QC, FQL, DQC |

FQL was clean and detached at `e8cd16eb490332924dfa2492097219f181765933`
(equal to `origin/master`). DQC was clean at
`341c52956ac445238cf95d71817451c4531efd7e`. No submodule source changed.
The reused dθ checkpoint is `step_040000`, params SHA256
`457edaaf0c4aed26963f130a414fd3de3862f45da0b1e2a07a7a01dd5c6f74da`.

| Check | Result |
|---|---|
| `py_compile` for v1.9g and modified layout builder | Passed before execution and after the sampling correction |
| `git diff --check` | Passed before each implementation commit |
| Pytest | Not run |
| Target reload | Both targets loaded with matching dataset ID, graph hash, h=5, discounted kind, gamma, and explicit loss mask |
| QC training | Not run; neither variant passed the gate |

## Memory policy, stage times, and peak RSS

Before execution, `free -g` reported 15 GiB total and 11 GiB available. Each
stage ran by itself in a `systemd-run --user --scope` with
`MemoryMax=min(40% × MemAvailable, 12 GiB)`, a 1-second psutil watcher that
stops above 80% of the cap, and `/usr/bin/time -v`. GPU preallocation was
disabled. No stage triggered the RSS watcher. Per-stage caps ranged from
4,824,319,590 to 4,915,137,740 bytes (about 4.49–4.58 GiB).

| Stage | Wall time | Maximum RSS | Exit |
|---|---:|---:|---:|
| Destination-only task-1 layout search | 28.63 s | 762,496 KiB | 0 |
| V1 robot-conditioned potential | 45.62 s | 2,880,448 KiB | 0 |
| V1 data graph and target | 5.31 s | 1,440,500 KiB | 0 |
| V1 target reload validation | 0.54 s | 121,864 KiB | 0 |
| V1 first C(t) sampling attempt (discarded) | 41.55 s | 2,741,792 KiB | 0 |
| V1 final C(t), 37 TD successes | 40.73 s | 2,741,496 KiB | 0 |
| V2 robot-conditioned potential | 23.41 s | 2,141,364 KiB | 0 |
| V2 data graph and target | 5.32 s | 1,440,300 KiB | 0 |
| V2 target reload validation | 0.52 s | 121,496 KiB | 0 |
| V2 first C(t) sampling attempt (discarded) | 18.63 s | 1,641,928 KiB | 0 |
| V2 final C(t), 37 TD successes | 17.93 s | 1,643,428 KiB | 0 |
| V1 reset starts and layout routes | 27.63 s | 2,847,704 KiB | 0 |
| V2 reset starts and layout routes | 7.48 s | 1,742,776 KiB | 0 |

The first C(t) calculations appended a partial final interval, unlike the
v1.9f sampling method. Those files are preserved under
`outputs/cube-double-play/v19/v19g/intermediate/pre_endpoint_fix/` and are
excluded below. After matching v1.9f's exact five-frame sampling, both final
C(t) calculations contain 843 points, matching the v1.9f baseline.

## Simplification and graph construction

| Component | v1.9e reference | v1.9g |
|---|---|---|
| Layout non-interference | Height-aware cube path ∪ effector path plus destination clearance | Destination cell at least 6 cm from the other cube; stacking exception; a supporting cube cannot move away |
| Lower-layer robot bridges | Candidate kNN, dθ/contact/object checks, K-free cap, layered budget B*=6 | Removed; one-layer data temporal graph |
| Terminal potentials | Placement-event and stationary nodes; robot-conditioned top-16 φ | Non-contact stationary nodes only; task goal rows have φ=0 |
| Robot time terms | dθ, capped at 80 | V1 dθ capped at 80; V2 max of normalized effector XYZ, yaw-mod-90°, and gripper-opening changes, capped at 80 frames |
| Layout graph search | v1.9d height-aware layout | 28.63 s, 762,496 KiB peak RSS |
| Combined graph and target | 7.90 s in v1.9e for task 1 | V1 5.31 s; V2 5.32 s |
| Node route type: data / bridge / upper-layer layout | 0.484% / 4.880% / 94.636% | V1 0.449% / 0% / 99.551%; V2 0.375% / 0% / 99.625% |

The v1.9e reference had 1,950 placement-event nodes, 84,547 finite
stationary potentials, and 86,497 unique potential nodes. V1.9g assigned no
placement-event potentials. There were 102,789 stationary nodes; 101,359 had
finite potential in each variant. V1 used the fallback `C_layout + 10.5` for
1,066 stationary nodes; V2 had no fallback nodes. Goal rows were explicitly
zeroed. The deduplicated potential artifact contained 101,457 states,
including goals.

| Variant | Selected τ p50 / p90 | Potential finite / fallback stationary nodes | Route type: data / upper-layer layout |
|---|---:|---:|---|
| V1, dθ | 19.447 / 52.397 | 101,359 / 1,066 | 0.449% / 99.551% |
| V2, physical feature time | 11.025 / 20.474 | 101,359 / 0 | 0.375% / 99.625% |

V2 reference p75 rates were `0.0197199 m/frame` for effector XYZ,
`0.0307376 rad/frame` for yaw, and `0.0380482 opening/frame` for the gripper.
They were measured over 535,375 non-contact, cube-stationary dataset
transitions.

## Layout and graph artifacts

| Item | Value |
|---|---|
| Layout state count | 3,625,072 |
| Goal layouts | 49 |
| Goal-reachable layouts | 608,125 |
| Evaluated edges | 5,394,439 |
| Maximum queue | 232,789 |
| Layout graph hash | Not assigned; the compact layout artifact stores state indices and `C_layout` |
| V1 graph hash | `d3cf65ceae5f6d15eb7affe5ad537b2a2c61d9bab33e23bbd04b112214e283fc` |
| V2 graph hash | `bcb30b7ff80a2c662cde4d6b9368ffc8eea27f05c94d8a415bba8f2b9cbf2fc8` |

## Start-state costs and selected discount

Each variant evaluated reset seeds 0–49. All 50 starts were reachable and in
the layout vocabulary. The TD reference median success length is 64 frames.
Both variants’ seed-0 first primitive moved cube 1; its layout route contained
two primitives, as did the median route length.

| Variant | C_start p10 / p50 / p90 | C_start p50 / TD median | γ ideal / selected | Seed-0 first cube | Layout primitives p50 / seed 0 |
|---|---:|---:|---:|---:|---:|
| V1, dθ | 146.033 / 165.177 / 200.425 | 2.581× | 0.993964 / 0.995 | 1 | 2 / 2 |
| V2, physical feature time | 154.770 / 173.110 / 179.588 | 2.705× | 0.994240 / 0.995 | 1 | 2 / 2 |

V1 and V2 use the same destination-only `C_layout`, so they share the same
layout graph and goal set. Both target builds used h=5 and the selected
discount γ=0.995.

## h=5 discounted targets

Statistics are over loss-masked rows. Normalized quantiles are
`y × (1−γ)`; capped fraction is `source == 2` among loss-masked rows.

| Variant | Valid / loss mask | Capped | y mean / p50 / p90 / max | `(1−γ)y` p10 / p50 / p90 | Target hash |
|---|---|---:|---|---|---|
| V1, dθ | 0.996 / 0.996 | 0.007766 | 171.135 / 174.178 / 184.720 / 200 | 0.765111 / 0.870892 / 0.923599 | `3baa28e801419971b737a301d87f560a03ec9c1a93cde10a2797d611c2b5a708` |
| V2, physical feature time | 0.996 / 0.996 | 0.007766 | 167.186 / 170.159 / 182.555 / 200 | 0.740307 / 0.850797 / 0.912775 | `10634ff4afaf2d09a5a9ef1dff89859eb4b9aa9404e082646997ed33d8312d66` |

Both target files contain 1,000,000 rows and reloaded with the expected task
dataset ID and graph hash.

## D5 — C(t) on the 37 successful TD trajectories

The state-matching rule follows v1.9f: stationary, non-contact states use
direct φ; other states use the nearest robot window among object-matched data
nodes (`δxy=4 cm`, `δz=1 cm`, matching contact). Each state is sampled every
five environment frames. The v1.9e baseline is from the same 37 successful
rollouts.

| Graph | Episode Spearman p10 / p50 / p90 | C/t slope p10 / p50 / p90 (steps/frame) | Unmatched |
|---|---:|---:|---:|
| v1.9e baseline | −0.463 / −0.011 / 0.471 | −3.650 / −0.671 / 0.922 | 22/843 (2.61%) |
| V1, dθ | −0.329 / 0.132 / 0.512 | −1.982 / 0.088 / 1.287 | 22/843 (2.61%) |
| V2, physical feature time | −0.294 / 0.044 / 0.357 | −1.516 / −0.006 / 1.109 | 22/843 (2.61%) |

| Graph | Phase | n | Mean / median ΔC per 5-step chunk | Positive ΔC fraction |
|---|---|---:|---:|---:|
| v1.9e baseline | Approach | 492 | +12.927 / 0.000 | 47.56% |
| v1.9e baseline | Transport | 234 | −49.010 / −9.500 | 34.19% |
| v1.9e baseline | Other | 43 | +5.055 / −3.563 | 27.91% |
| V1, dθ | Approach | 492 | +8.902 / 0.000 | 46.95% |
| V1, dθ | Transport | 234 | −33.427 / −5.894 | 35.90% |
| V1, dθ | Other | 43 | −0.771 / −3.247 | 30.23% |
| V2, physical feature time | Approach | 492 | +7.712 / −0.327 | 40.04% |
| V2, physical feature time | Transport | 234 | −32.567 / −8.000 | 34.62% |
| V2, physical feature time | Other | 43 | −1.526 / −1.584 | 44.19% |

For the 36 sampled approach-to-transport transitions, ΔC p10 / p50 / p90 was
`−112.364 / −5.000 / 161.650` for V1 and
`−110.868 / 5.158 / 180.283` for V2. V1 had the highest increase fraction in
approach. V2 had its highest fraction in the “other” phase; its mean ΔC there
was still negative. C therefore did not become monotone on the successful TD
trajectories.

| Variant | Spearman p50 ≤ −0.5 | Approach positive fraction ≤25% | Gate |
|---|---:|---:|---|
| V1, dθ | `+0.132` — No | 46.95% — No | Fail |
| V2, physical feature time | `+0.044` — No | 40.04% — No | Fail |

## Training decision and artifacts

QC graph training was not run because neither variant passed both gates. No
policy success curve or post-training failure classification was generated.

- Run commands: [RUN_v1.9g.md](RUN_v1.9g.md)
- Destination-only layout: `outputs/cube-double-play/v19/v19g/layout/task1/`
- V1 potentials / graph / target: `outputs/cube-double-play/v19/v19g/potentials/v1/`, `outputs/cube-double-play/v19/v19g/graphs/v1/`
- V2 potentials / graph / target: `outputs/cube-double-play/v19/v19g/potentials/v2/`, `outputs/cube-double-play/v19/v19g/graphs/v2/`
- V1 / V2 trajectory C: `outputs/cube-double-play/v19/v19g/trajectory_C_v1.json`, `outputs/cube-double-play/v19/v19g/trajectory_C_v2.json`
- Reset starts / route counts: `outputs/cube-double-play/v19/v19g/starts_v1.json`, `outputs/cube-double-play/v19/v19g/starts_v2.json`
- Stage timing and memory records: `outputs/cube-double-play/v19/v19g/logs/`
- Discarded first trajectory calculations: `outputs/cube-double-play/v19/v19g/intermediate/pre_endpoint_fix/`

## Push 명령

- QC (`graph-critic`): 변경 없음.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) commits pending push: `18c21ef Implement v1.9e robot-conditioned layout potentials`; `96db121 Record v1.9e robot-conditioned graph results`; `4cbd490 Add v1.9f checkpoint diagnostics`; `fab3db3 Fix v1.9f evaluation artifact paths`; `4088258 Write v1.9f evaluation summary to file`; `ba07e1e Record cube task success in v1.9f rollouts`; `486b148 Serialize unmatched v1.9f costs as null`; `7ddcadb Restrict v1.9f T ranking states to successes`; `4e998a4 Record v1.9f QC graph diagnostics`; `a7a1975 Implement v1.9g simplified cube graphs`; `1ab2395 Match v1.9g trajectory sampling to v1.9f`; this results-report commit is listed by the command below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
