# Laptop sm_120 setup report

작성일: 2026-11-30

## 1. Machine information

| 항목 | 결과 |
|---|---|
| OS | Ubuntu 24.04.5 LTS (Noble) |
| Kernel | Linux 7.0.0-44-generic |
| Architecture | x86_64 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| Compute capability | 12.0 |
| Driver | 595.99.02 |
| VRAM | 8,151 MiB (about 8 GiB) |
| CPU | AMD Ryzen 9 8940HX with Radeon Graphics; 16 cores / 32 threads |
| RAM | 30 GiB total; 24 GiB available during the initial check |
| Disk | 320 GiB filesystem; 285 GiB available at `/home/yjw/graphcritic` |
| `systemctl --user` | `running` |
| `/usr/bin/time` | Present; GNU Time |
| EGL | `/lib/x86_64-linux-gnu/libEGL.so.1` present |

Repository preconditions matched: root HEAD `3f4fe7090195f62d2b4697b024d5440502ba810c`
on `v2.1b-local-rate-graph`; DQC `eab8dac`, FQL `e8cd16e`, QC `a687a0e`.
The worktree was clean before creating `laptop-sm120`.

## 2. Environment and package versions

Environment: `bench` (linux-64), installed using its existing lock. Pixi
`0.85.0`; Python `3.11.18`.

| Package | Version |
|---|---|
| jax / jaxlib | 0.6.0 / 0.6.0 |
| jax-cuda12-plugin / jax-cuda12-pjrt | 0.6.0 / 0.6.0 |
| flax / optax | 0.10.5 / 0.2.4 |
| mujoco / robosuite / robomimic / h5py | 3.3.1 / 1.5.1 / 0.4.0 / 3.13.0 |
| nvidia-cublas-cu12 | 12.8.4.1 |
| nvidia-cuda-cupti-cu12 / nvidia-cuda-nvcc-cu12 | 12.8.90 / 12.8.93 |
| nvidia-cuda-runtime-cu12 / nvidia-cudnn-cu12 | 12.8.90 / 9.8.0.87 |
| nvidia-cufft-cu12 / nvidia-cusolver-cu12 | 11.3.3.83 / 11.7.3.90 |
| nvidia-cusparse-cu12 / nvidia-nccl-cu12 | 12.5.8.93 / 2.26.2.post1 |
| nvidia-nvjitlink-cu12 | 12.8.93 |

The initial plain Pixi install stopped while building `egl-probe==1.0.2`:
first because CMake was absent, then because CMake 4.5 removed compatibility
with the package's `cmake_minimum_required(VERSION 2.8.12)`. It completed with
the unchanged lock by providing `cmake<4`, `make`, `c-compiler`, and
`cxx-compiler` through a temporary `pixi exec` environment. No dependency or
lock file was changed. E2 and E3 passed on `bench`, so no `bench-sm120`
environment was added.

## 3. E1–E7 checks

| Check | Result | Measurement / message |
|---|---|---|
| E1 imports | Pass | Imported JAX, Flax, Optax, MuJoCo, robosuite, robomimic, h5py, graphcritic, and DQC `agents.dqc`. `agents.dqc` was imported with DQC's script directory first, matching `main.py`. |
| E2 GPU | Pass | `jax.devices()` returned one `CudaDevice(id=0)`. `jax.print_environment_info()` reported jax/jaxlib 0.6.0, RTX 5060 Laptop GPU, one local device, Python 3.11.18, and driver 595.99.02. |
| E3 kernels | Pass | JIT 4096×4096 float32 matmul: 1.477 s. DQC flow loss with 23 observation + 35 action-chunk + 1 time input, 1024×4 actor, batch 256: one Adam grad step in 6.234 s. No ptxas or “unsupported” warnings observed. |
| E4 determinism | Pass | Same-key normal arrays matched. Two grad steps from the same initialization and batch had maximum parameter difference `0`. |
| E5 MuJoCo | Pass | With `MUJOCO_GL=egl`, Can (`PickPlaceCan`) and Square (`NutAssemblySquare`) both reset and completed 10 random actions. Observation shape `(23,)`; action shape `(7,)`. Non-blocking robosuite warnings noted below. |
| E6 datasets | Pass | Can SHA-256 `c4a34c837913446d295c6ca38f2b31888d69812198478af470ecb84a99e9f7d7`; Square `da7dee0b6da49feae81dbde8fc6508660788e2131098f72ca44f60528405172d`. |
| E7 runner tools | Pass | `systemd-run --user --scope -p MemoryMax=1G true` and `/usr/bin/time -v true` both exited successfully. |

E1/E5 emitted robosuite notices that no private macro file, `robosuite_models`,
or mink IK was found. The tested single-arm Panda Can/Square environments
worked without them. An in-sandbox JAX attempt could not see `/dev/nvidia*`; the
same E2/E3 commands passed when run with GPU access.

## 4. Required system packages

No additional system package was needed, and no apt command was run. The EGL
runtime library was already present. The one-time `egl-probe` build tools were
provided by Pixi's temporary environment rather than installed system-wide.

## 5. Changed files and reasons

- `experiments/v21_run.sh`, `experiments/v21_run_stage.sh`,
  `experiments/v21b_run.sh`, `experiments/v21b_run_stage.sh`: resolve `ROOT`
  from the script location and support the `GRAPHCRITIC_ROOT` override instead
  of hard-coding `/home/url/graphcritic`.
- `docs/RUN_laptop_sm120.md`: laptop CLI for subset regeneration, v2.1b A0,
  artifact comparison, BC smoke run, and later branch checkout.
- `docs/reports/laptop_sm120_setup.md`: this machine and environment report.
- `pixi.toml` and `pixi.lock`: unchanged.

On the desktop, verify the default root rule with:

```bash
cd /home/url/graphcritic
SCRIPT_DIR=$(cd -- "$(dirname -- experiments/v21_run.sh)" && pwd -P)
ROOT=${GRAPHCRITIC_ROOT:-"$(cd -- "$SCRIPT_DIR/.." && pwd -P)"}
printf 'ROOT=%s\n' "$ROOT"
test "$ROOT" = /home/url/graphcritic
```

## 6. Runbook summary

`docs/RUN_laptop_sm120.md` contains R1 subset-only regeneration and SHA-256
checks; R2 v2.1b A0 and graph artifact hashes; R2′ rsync reuse; R3 Can BC smoke
training for exactly 2,000 updates and five evaluation episodes, with steps/s,
episode-time, and GPU-memory capture; and R4 desktop-branch checkout and
locked Pixi installation steps. Codex did not run subset generation, A0, or
training.

Desktop merge after pushing this branch: `git fetch origin && git switch v2.1b-local-rate-graph && git merge --no-ff origin/laptop-sm120`.

## push 명령

Push order is QC, FQL, DQC, then root.

- QC (`third_party/qc`): 변경 없음.
- FQL (`third_party/fql`): 변경 없음.
- DQC (`third_party/dqc`): 변경 없음.
- Root: `laptop-sm120`; commit title `Prepare laptop sm_120 experiment environment`.

The root's first push creates `origin/laptop-sm120`. The command lists commits
against the original base branch (with hash and title), then pushes:

```bash
cd /home/yjw/graphcritic && git status -sb && git log --oneline origin/v2.1b-local-rate-graph..HEAD && git push origin laptop-sm120
```

The `git log` output is the copyable hash-and-title list for the root commits
being pushed. No push was performed by Codex.
