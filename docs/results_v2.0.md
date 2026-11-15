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

## push 명령

- QC (`graph-critic`): `66eb7f7 Add v2.0 robomimic BC evaluation and target checks`.
- FQL (`master`): 변경 없음.
- DQC (`graph-critic`): 변경 없음.
- Root (`quasi_develop`) pending commits: `18c21ef Implement v1.9e robot-conditioned layout potentials`; `96db121 Record v1.9e robot-conditioned graph results`; `4cbd490 Add v1.9f checkpoint diagnostics`; `fab3db3 Fix v1.9f evaluation artifact paths`; `4088258 Write v1.9f evaluation summary to file`; `ba07e1e Record cube task success in v1.9f rollouts`; `486b148 Serialize unmatched v1.9f costs as null`; `7ddcadb Restrict v1.9f T ranking states to successes`; `4e998a4 Record v1.9f QC graph diagnostics`; `a7a1975 Implement v1.9g simplified cube graphs`; `1ab2395 Match v1.9g trajectory sampling to v1.9f`; `eb57bfa Record v1.9g graph monotonicity results`; `4f7e1dc Implement v2.0 robomimic MH graph workflow`; `c00535f Load v2.0 adapter outside QC env package shadowing`; `2a1007d Guard robomimic simulator cleanup in S1`; `71b7bd9 Replay v2.0 pose samples in demo-specific models`; `15add55 Copy v2.0 initial pose samples before state replay`; this report commit is current `HEAD` and will be shown by `git log` below.

```bash
cd /home/url/graphcritic/third_party/qc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic/third_party/fql && git status -sb && git log --oneline origin/master..HEAD && git push origin master
cd /home/url/graphcritic/third_party/dqc && git status -sb && git log --oneline origin/graph-critic..HEAD && git push origin graph-critic
cd /home/url/graphcritic && git status -sb && git log --oneline origin/quasi_develop..HEAD && git push origin quasi_develop
```
