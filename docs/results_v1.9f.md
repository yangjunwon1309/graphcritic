Dataset: OGBench cube-double-play 표준 데이터(100만), singletask task 1(진단만).

# Graph Critic v1.9f — QC graph failure diagnostics

Date: 2026-11-15  
Branch: `quasi_develop`; QC fork branch: `graph-critic`

## 판단 요약

- G의 seeded 재평가 실패는 cube 0 이탈(27/50, 54%)과 cube 1을 목표에서 4 cm 밖에 놓음(14/50, 28%)에 집중됐다. T는 37/50(74%) 성공했다. 첫 cube 1 파지까지의 중앙값은 G 100.5스텝, T 32스텝이었다.
- T 성공 궤적에서 graph C는 거의 단조 감소하지 않았다(episode Spearman 중앙값 −0.011, C/t 기울기 중앙값 −0.671). C 증가 chunk 비율은 접근 47.6%로 가장 높았고 접근 단계 평균 ΔC도 +12.93이었다.
- 후보 순위에서 TD는 G 방문 상태의 운반·기타 및 T 방문 상태의 운반에서 graph보다 높은 중앙 Spearman과 낮거나 같은 regret를 보였다. 다만 접근 단계에서는 두 critic 모두 순위가 약했다. 접근 후보의 graph 점수 범위 중앙값은 2.5–2.7스텝인데 후보 실제 길이의 표준편차 중앙값은 70–79스텝으로, 그 구간에서 graph 점수 해상도가 작았다. 각 source×phase의 상태 수는 5다.

## Commits, clean state, and checks

| Stage | Root execution commit | QC execution commit | `git_dirty` at start |
|---|---|---|---|
| G/T seeded checkpoint evaluations | `ba07e1e3b89580b22f45730239537a3dcb703322` | `f12e624ff62a23c77366e751832361fe8a017f79` | `false` in root, QC, FQL, DQC |
| T successful-trajectory C analysis | `486b148acd0a282d94ead7da6e18bb7951b1ca6c` | unchanged | `false` in all four repositories |
| Candidate ranking, corrected T-success sample | `7ddcadbd2331f97f886b654522faec0a36e394bd` | unchanged | `false` in all four repositories |

FQL was detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to
`origin/master`; DQC was clean at
`341c52956ac445238cf95d71817451c4531efd7e`. No submodule source changed.
Root implementation commits were `4cbd490`, `fab3db3`, `4088258`, `ba07e1e`,
`486b148`, and `7ddcadb`. The runbook is [RUN_v1.9f.md](RUN_v1.9f.md).

| Check | Result |
|---|---|
| `py_compile experiments/v19f_diagnostics.py` | Passed after each code change |
| `git diff --check` | Passed |
| Pytest | Not run |
| Training | None |

## Memory policy and stage timings

At the start, `free -g` reported 15 GiB total and 11 GiB available. Each stage
ran alone in a `systemd-run --user --scope` with
`MemoryMax=min(40% × MemAvailable, 12 GiB)`, a one-second psutil RSS watcher
that terminates above 80% of the cap, and `/usr/bin/time -v`. GPU preallocation
was disabled. No successful stage triggered the RSS watcher.

| Successful stage | MemoryMax | `/usr/bin/time -v` max RSS | Wall time | Exit |
|---|---:|---:|---:|---:|
| G, 50 seeded episodes | 4,880,462,643 B | 2,098,660 KiB | 1:08.29 | 0 |
| T, 50 seeded episodes | 4,882,076,467 B | 2,077,604 KiB | 0:42.03 | 0 |
| C(t), 37 successful T episodes | 4,898,847,129 B | 2,750,704 KiB | 0:45.36 | 0 |
| Candidate ranking, 30 states | 4,917,072,691 B | 2,029,988 KiB | 11:03.96 | 0 |

Discarded attempts and their logs are retained under
`outputs/cube-double-play/v19/v19f/`.

| Attempt | Max RSS | Wall time | Outcome |
|---|---:|---:|---|
| Initial G evaluation | 2,095,704 KiB | 1:06.73 | Exit 1 after evaluation: summary path had been created as a directory |
| Initial T evaluation | 2,073,972 KiB | 0:40.46 | Same summary-path error after evaluation |
| Path-fixed G evaluation | 2,097,688 KiB | 1:06.28 | Exit 0, archived; success check incorrectly used `reward > 0.5` for dense −2/−1/0 rewards |
| Path-fixed T evaluation | 2,073,708 KiB | 0:36.21 | Exit 0, archived; same success-check error |
| Initial C(t) serialization | 2,750,852 KiB | 0:45.96 | Exit 1 because unmatched C values were NaN; writer now serializes non-finite values as JSON `null` |
| Initial candidate ranking | 2,031,476 KiB | 12:24.17 | Completed, archived, then recomputed because the T state selector could include unsuccessful episodes |

The final evaluation summaries use the environment's per-step task-success
flag, and the rollout NPZ files include that flag at every step. The final
ranking uses five states in each of G/T × approach/transport/other; all 15 T
states are from successful episodes and all 15 G states are from failures.

## (a) Checkpoint rollout failures

Both checkpoints were restored and run for reset seeds 0–49 with 50 episodes,
five-step chunks, and no updates. Final evaluation CSV success is shown for
comparison. G's seeded result matches its CSV value; T's 0.74 is 0.04 below
its final CSV evaluation value of 0.78.

| Checkpoint | Success | Cube 0 moved >4 cm from goal | Cube 1 never grasped/lifted 2 cm | Grasped, released >4 cm from goal | Grasped, time limit | Other | Final CSV success |
|---|---:|---:|---:|---:|---:|---:|---:|
| G — v1.9e QC graph | 6/50 (0.12) | 27/50 (0.54) | 3/50 (0.06) | 14/50 (0.28) | 0/50 | 0/50 | 0.12 |
| T — v1.8b QC TD | 37/50 (0.74) | 1/50 (0.02) | 7/50 (0.14) | 5/50 (0.10) | 0/50 | 0/50 | 0.78 |

Categories follow the requested priority order, with success taking priority
over any earlier failure condition. “Grasped” means contact while cube 1 is at
least 2 cm above its reset height. Release distances pool release events and
measure cube 1 to its goal.

| Checkpoint | First grasp step p10 / p50 / p90 | Grasp count p10 / p50 / p90 | Release-to-goal distance p50 / p90 |
|---|---|---|---|
| G | 29.0 / 100.5 / 381.6 | 0 / 1 / 3 | 0.1585 / 0.4327 m |
| T | 27.2 / 32.0 / 165.8 | 0 / 1 / 2 | 0.2261 / 0.3918 m |

## (b) Graph C along successful T trajectories

C was sampled every five environment steps on the 37 successful T episodes:
843 state points total. Stationary, non-contact windows use the v1.9e
robot-conditioned potential; other states use the nearest data node satisfying
the requested object-position and contact match. Episode Spearman and linear
regression fit C against elapsed frames.

| Measure | Result |
|---|---:|
| Episode Spearman(C, t), p10 / p50 / p90 | −0.463 / −0.011 / 0.471 |
| Episode linear slope, C steps per frame, p10 / p50 / p90 | −3.650 / −0.671 / 0.922 |
| Unmatched states | 22/843 (2.61%) |
| Matched data nodes / stationary potentials | 411 / 410 |

| Phase assigned to earlier point in chunk | Finite ΔC chunks | Mean ΔC per 5-step chunk | Median ΔC | Positive ΔC fraction |
|---|---:|---:|---:|---:|
| Approach | 492 | +12.927 | 0.000 | 47.56% |
| Transport | 234 | −49.010 | −9.500 | 34.19% |
| Other (after grasp) | 43 | +5.055 | −3.563 | 27.91% |

C was not monotone along the successful behavior. Increases were most frequent
during approach; the mean also increased in the post-grasp “other” phase.

## (c) Critic ranking on policy-visited states

At each state, 32 action chunks were sampled from G's flow BC actor. Both
critics scored the same chunks. `G_true` is the mean of two T-policy
continuations after each candidate chunk, capped at 300 steps; failure is
scored as 400 (300 plus the 100-step penalty). Spearman is between critic
score and `−G_true`; regrets are in environment steps. Graph score range is
the max-minus-min candidate score after conversion to step units. Each row
contains five states.

| State source | Phase | Graph Spearman p50 | TD Spearman p50 | Graph top-1 regret p50 | TD top-1 regret p50 | `G_true` SD p50 | Graph score range p50 (steps) |
|---|---|---:|---:|---:|---:|---:|---:|
| G rollout | Approach | −0.063 | −0.186 | 186.5 | 172.0 | 70.10 | 2.51 |
| G rollout | Transport | 0.063 | 0.309 | 33.5 | 30.0 | 6.07 | 6.89 |
| G rollout | Other | −0.096 | 0.233 | 122.0 | 68.0 | 53.99 | 9.31 |
| T successful rollout | Approach | −0.025 | −0.121 | 22.5 | 5.5 | 78.68 | 2.70 |
| T successful rollout | Transport | 0.126 | 0.529 | 26.0 | 0.0 | 38.34 | 17.42 |
| T successful rollout | Other | 0.052 | 0.077 | 0.0 | 0.0 | 0.17 | 4.25 |

Across all 30 states, the median graph score range was 4.16 steps. TD ranked
candidates better in transport for both state sources and in the other phase
of G states; approach rankings were weak for both. The small graph score
range relative to `G_true` variation is clearest in approach. In T's other
phase, `G_true` itself had little candidate variation, and both median regrets
were zero.

## Artifact paths

- G evaluation and per-step rollout: `outputs/cube-double-play/v19/v19f/eval/G/`
- T evaluation and per-step rollout: `outputs/cube-double-play/v19/v19f/eval/T/`
- Successful-T trajectory C: `outputs/cube-double-play/v19/v19f/trajectory_C.json`
- Corrected 30-state ranking: `outputs/cube-double-play/v19/v19f/candidate_ranking.json`
- Discarded attempts: `outputs/cube-double-play/v19/v19f/eval/first_attempt/`, `outputs/cube-double-play/v19/v19f/eval/reward_threshold_bug/`, `outputs/cube-double-play/v19/v19f/intermediate/`, and stage logs under `outputs/cube-double-play/v19/v19f/logs/`
- Run commands: [RUN_v1.9f.md](RUN_v1.9f.md)

## push 명령

- QC (`graph-critic`): 변경 없음.
- FQL (`master`): 변경 없음; detached at `e8cd16eb490332924dfa2492097219f181765933`, equal to `origin/master`.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits: `18c21ef Implement v1.9e robot-conditioned layout potentials`; `96db121 Record v1.9e robot-conditioned graph results`; `4cbd490 Add v1.9f checkpoint diagnostics`; `fab3db3 Fix v1.9f evaluation artifact paths`; `4088258 Write v1.9f evaluation summary to file`; `ba07e1e Record cube task success in v1.9f rollouts`; `486b148 Serialize unmatched v1.9f costs as null`; `7ddcadb Restrict v1.9f T ranking states to successes`; and this report commit, whose hash/title the command prints.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
