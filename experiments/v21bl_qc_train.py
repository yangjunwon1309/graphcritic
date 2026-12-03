#!/usr/bin/env python3
"""Run QC/FQL from the QC fork with a root-owned robomimic loader.

This wrapper keeps the QC fork untouched, supplies subset HDF5 arrays and
suppresses QC's forced final offline evaluation for these train-only runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "third_party/qc"
sys.path.insert(0, str(QC))
sys.path.insert(1, str(ROOT / "experiments"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _flatten_hdf5_memmap(task: str, source: Path, cache_dir: Path):
    """Stream flat robomimic rows into task-local NPY memmaps."""
    import h5py
    import numpy as np

    keys = (
        ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
         "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos", "object")
        if task == "transport" else
        ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as h5:
        names = sorted(h5["data"], key=lambda name: int(name.removeprefix("demo_")))
        lengths = [int(h5[f"data/{name}"].attrs["num_samples"]) for name in names]
        total = sum(lengths)
        first = h5[f"data/{names[0]}"]
        obs_dim = sum(int(first[f"obs/{key}"].shape[-1]) for key in keys)
        action_dim = int(first["actions"].shape[-1])
        arrays = {
            "observations": np.lib.format.open_memmap(cache_dir / "observations.npy", mode="w+",
                                                       dtype=np.float32, shape=(total, obs_dim)),
            "next_observations": np.lib.format.open_memmap(cache_dir / "next_observations.npy", mode="w+",
                                                            dtype=np.float32, shape=(total, obs_dim)),
            "actions": np.lib.format.open_memmap(cache_dir / "actions.npy", mode="w+",
                                                  dtype=np.float32, shape=(total, action_dim)),
            "rewards": np.lib.format.open_memmap(cache_dir / "rewards.npy", mode="w+",
                                                  dtype=np.float32, shape=(total,)),
            "terminals": np.lib.format.open_memmap(cache_dir / "terminals.npy", mode="w+",
                                                    dtype=np.float32, shape=(total,)),
            "masks": np.lib.format.open_memmap(cache_dir / "masks.npy", mode="w+",
                                                dtype=np.float32, shape=(total,)),
        }
        offsets = [0]
        cursor = 0
        for name, length in zip(names, lengths):
            group = h5[f"data/{name}"]
            stop = cursor + length
            arrays["observations"][cursor:stop] = np.concatenate(
                [np.asarray(group[f"obs/{key}"]) for key in keys], axis=-1)
            arrays["next_observations"][cursor:stop] = np.concatenate(
                [np.asarray(group[f"next_obs/{key}"]) for key in keys], axis=-1)
            arrays["actions"][cursor:stop] = group["actions"]
            rewards = np.asarray(group["rewards"], dtype=np.float32).reshape(-1)
            terminals = np.asarray(group["dones"], dtype=np.float32).reshape(-1)
            arrays["rewards"][cursor:stop] = rewards
            arrays["terminals"][cursor:stop] = terminals
            arrays["masks"][cursor:stop] = 1.0 - terminals
            cursor = stop
            offsets.append(cursor)
    for array in arrays.values():
        array.flush()
    offsets = np.asarray(offsets, dtype=np.int64)
    np.save(cache_dir / "demo_offsets.npy", offsets, allow_pickle=False)
    return arrays, offsets, names


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("can", "square", "transport"))
    parser.add_argument("method", choices=("qc", "fql"))
    parser.add_argument("dataset_path")
    parser.add_argument("save_dir")
    args, flags = parser.parse_known_args()

    # Desktop baselines are offline experiments; QC's default wandb.init
    # otherwise attempts an online login before any update is run.
    os.environ["WANDB_MODE"] = "offline"

    from experiments.v21bl_eval_adapter import _prefer_repo
    _prefer_repo("qc")
    dataset_path = Path(args.dataset_path).expanduser().resolve()
    memmap_dir = Path(args.save_dir).expanduser().resolve().parent.parent / "data/cache"
    flat_arrays, demo_offsets, demo_names = _flatten_hdf5_memmap(args.task, dataset_path, memmap_dir)
    flat = {**flat_arrays, "demo_offsets": demo_offsets, "demo_names": demo_names}
    task_env = f"{args.task}-mh-low_dim"
    horizon = {"can": 400, "square": 400, "transport": 800}[args.task]
    created = {}

    from envs.robomimic_utils import RobomimicLowdimWrapper, low_dim_keys_for_env
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils

    # ``main`` imports its loader into a local symbol, so replace that exact
    # callable with an adapter over the root's QC-ordered HDF5 arrays.
    def make_env_and_datasets(env_name, frame_stack=None, action_clip_eps=1e-5,
                              robomimic_input_type=None):
        if env_name != task_env or frame_stack is not None or robomimic_input_type is not None:
            raise ValueError(f"unexpected QC loader request: {env_name}, {frame_stack}, {robomimic_input_type}")
        env_meta = FileUtils.get_env_metadata_from_dataset(str(dataset_path))
        raw_env = EnvUtils.create_env_from_metadata(
            env_meta=env_meta, render=False, render_offscreen=False)
        env = RobomimicLowdimWrapper(
            raw_env, low_dim_keys=low_dim_keys_for_env(env_name),
            max_episode_length=horizon)
        env.seed(0)
        created["env"] = env
        data = {
            "observations": flat["observations"],
            "next_observations": flat["next_observations"],
            "actions": flat["actions"],
            "rewards": flat["rewards"],
            "terminals": flat["terminals"],
            "masks": flat["masks"],
        }
        return env, env, data, None

    source_path = QC / "main.py"
    source = source_path.read_text()
    replacements = (
        ("from envs.env_utils import make_env_and_datasets\n",
         "make_env_and_datasets = _v21bl_loader\n"),
        ("    flag_dict = get_flag_dict()\n",
         "    FLAGS.agent.encoder = None  # low-dimensional task; resolve QC placeholder\n"
         "    flag_dict = get_flag_dict()\n"),
        ("        if should_eval:\n",
         "        if should_eval and FLAGS.eval_interval != 0:\n"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"QC runtime adapter expected one source marker: {old!r}")
        source = source.replace(old, new, 1)

    sys.argv = [str(source_path), *flags, f"--save_dir={args.save_dir}"]
    namespace = {"__name__": "__main__", "__file__": str(source_path),
                 "__package__": None, "_v21bl_loader": make_env_and_datasets}
    exit_code = 0
    try:
        exec(compile(source, str(source_path), "exec"), namespace)
    except SystemExit as exc:
        exit_code = int(exc.code or 0)
    if exit_code != 0:
        raise SystemExit(exit_code)

    qc_flags = namespace["FLAGS"]
    run_dir = Path(qc_flags.save_dir).resolve()
    actual_flags_path = run_dir / "flags.json"
    effective = {
        "task": args.task, "method": args.method,
        "dataset_path": str(dataset_path), "dataset_sha256": _sha256(dataset_path),
        "rows": int(len(flat["actions"])), "demo_count": int(len(flat["demo_offsets"]) - 1),
        "demo_offsets": flat["demo_offsets"].tolist(),
        "action_dim": int(flat["actions"].shape[-1]),
        "observation_dim": int(flat["observations"].shape[-1]),
        "data_memmaps": {key: str(memmap_dir / f"{key}.npy") for key in flat_arrays},
        "reward_transform": "QC main.py subtracts 1.0 from robomimic rewards",
        "eval_suppression": {
            "requested_eval_interval": int(qc_flags.eval_interval),
            "requested_eval_episodes": int(qc_flags.eval_episodes),
            "runtime_guard": "if should_eval and FLAGS.eval_interval != 0",
            "qc_source_modified": False,
        },
        "resolved_agent_config": qc_flags.agent.to_dict(),
        "flags_path": str(actual_flags_path),
        "flags_sha256": _sha256(actual_flags_path),
    }
    (run_dir / "v21bl_effective_flags.json").write_text(
        json.dumps(effective, indent=2, sort_keys=True) + "\n")
    if created.get("env") is not None:
        created["env"].close()
    print(json.dumps({"run_dir": str(run_dir), "effective_flags": effective},
                     indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
