#!/usr/bin/env python3
"""Replay Can MG demonstrations in the current robosuite environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np

SOURCE = Path.home() / ".robomimic/can/mg/low_dim_sparse_v15.hdf5"
OUTPUT = Path.home() / ".robomimic/can/mg/low_dim_sparse_v15_resim.hdf5"
EXPECTED_SHA256 = "1348033e86dea8bb117c7fe21f044b4239019d690adf07f7ed401253a88161d7"
OUT = ROOT / "outputs/robomimic/can_mg/v20y"
OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
CHECKPOINT_ROWS = (1, 10, 50, 100, 150)  # one-based transition indices


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _demo_sort(name: str) -> int:
    return int(name.removeprefix("demo_"))


def _decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _payload(group: h5py.Group, state: np.ndarray) -> dict:
    payload = {"states": np.asarray(state)}
    for key in ("model_file", "ep_meta"):
        value = group.attrs.get(key)
        if value is not None:
            payload["model" if key == "model_file" else key] = _decode(value)
    return payload


def _make_env(dataset: Path):
    from robomimic.config import config_factory
    from robomimic.utils import env_utils, file_utils, obs_utils

    obs_utils.initialize_obs_utils_with_config(config_factory(algo_name="bc"))
    meta = file_utils.get_env_metadata_from_dataset(str(dataset))
    env = env_utils.create_env_from_metadata(
        env_meta=meta, render=False, render_offscreen=False, use_image_obs=False
    )
    return env, meta


def _close_env(env) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()
    else:
        close = getattr(getattr(env, "env", None), "close", None)
        if callable(close):
            close()


def _flat_states(env) -> np.ndarray:
    # env.get_state() serializes the full XML and episode metadata each call.
    # The resimulation only needs the MuJoCo state vector aligned with obs_t.
    return np.asarray(env.env.sim.get_state().flatten())


def _replay_demo(env, group: h5py.Group, *, save_rows: bool = False) -> dict:
    actions = group["actions"]
    n = len(actions)
    obs = env.reset_to(_payload(group, np.asarray(group["states"][0])))
    observations = {key: np.array(obs[key], copy=True) for key in obs}
    state_rows = [] if save_rows else None
    rewards = []
    dones = []
    first_success = None
    for index in range(n):
        state = _flat_states(env)
        if save_rows:
            state_rows.append(state.copy())
        obs_next, reward, done, _info = env.step(np.asarray(actions[index]))
        rewards.append(float(reward))
        dones.append(bool(done))
        if first_success is None and float(reward) > 0.0:
            first_success = index + 1
        observations = {key: np.array(value, copy=True) for key, value in obs_next.items()}
    return {
        "states": np.asarray(state_rows) if save_rows else None,
        "rewards": np.asarray(rewards),
        "dones": np.asarray(dones),
        "first_success_frame": first_success,
        "success": first_success is not None,
        "last_observation": observations,
        "num_actions": n,
    }


def gate() -> dict:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    source_hash = _sha256(SOURCE)
    if source_hash != EXPECTED_SHA256:
        raise RuntimeError(f"source SHA256 mismatch: {source_hash}")
    env, env_meta = _make_env(SOURCE)
    records = []
    try:
        with h5py.File(SOURCE, "r") as src:
            names = sorted(src["data"].keys(), key=_demo_sort)
            if len(names) != 3900:
                raise RuntimeError(f"expected 3900 demos, got {len(names)}")
            for name in names[:5]:
                first = _replay_demo(env, src[f"data/{name}"], save_rows=True)
                second = _replay_demo(env, src[f"data/{name}"], save_rows=True)
                states_equal = np.array_equal(first["states"], second["states"])
                state_max_diff = float(np.max(np.abs(first["states"] - second["states"])))
                rewards_equal = np.array_equal(first["rewards"], second["rewards"])
                dones_equal = np.array_equal(first["dones"], second["dones"])
                row = {
                    "demo": name,
                    "steps": first["num_actions"],
                    "states_shape": list(first["states"].shape),
                    "states_dtype": str(first["states"].dtype),
                    "states_exact_equal": bool(states_equal),
                    "states_max_abs_diff": state_max_diff,
                    "rewards_exact_equal": bool(rewards_equal),
                    "dones_exact_equal": bool(dones_equal),
                    "first_success_frame_replay_1": first["first_success_frame"],
                    "first_success_frame_replay_2": second["first_success_frame"],
                }
                records.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)
    finally:
        _close_env(env)
    passed = len(records) == 5 and all(
        row["states_exact_equal"] and row["rewards_exact_equal"] and row["dones_exact_equal"]
        for row in records
    )
    result = {
        "source": str(SOURCE),
        "source_sha256": source_hash,
        "output": str(OUTPUT),
        "robomimic_version": importlib.metadata.version("robomimic"),
        "env_meta": env_meta,
        "determinism_demos": records,
        "passed": passed,
        "criterion": "five demos replayed twice; states, rewards, and dones exactly equal",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "determinism_gate.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"gate_passed": passed, "gate_path": str(path)}, indent=2), flush=True)
    if not passed:
        raise SystemExit(5)
    return result


def _copy_attrs(source, destination) -> None:
    for key, value in source.attrs.items():
        destination.attrs[key] = value


def _create_matrix_dataset(group: h5py.Group, name: str, n: int, tail_shape: tuple[int, ...], dtype) -> h5py.Dataset:
    return group.create_dataset(name, shape=(n,) + tail_shape, dtype=dtype, chunks=True)


def resimulate() -> dict:
    gate_path = OUT / "determinism_gate.json"
    if not gate_path.is_file() or not json.loads(gate_path.read_text()).get("passed"):
        raise RuntimeError("determinism gate is absent or failed; refusing full replay")
    source_hash = _sha256(SOURCE)
    if source_hash != EXPECTED_SHA256:
        raise RuntimeError(f"source SHA256 mismatch: {source_hash}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    env, env_meta = _make_env(SOURCE)
    original_success, replay_success, first_original, first_replay = [], [], [], []
    position_errors = {str(t): {"eef": [], "object": []} for t in CHECKPOINT_ROWS}
    action_digests_match = True
    demo_lengths = []
    try:
        with h5py.File(SOURCE, "r") as src, h5py.File(temporary, "w") as dst:
            _copy_attrs(src, dst)
            # Keep root-level objects outside /data exactly as they are.
            for key in src.keys():
                if key != "data":
                    src.copy(key, dst)
            src_data, dst_data = src["data"], dst.create_group("data")
            _copy_attrs(src_data, dst_data)
            names = sorted(src_data.keys(), key=_demo_sort)
            if len(names) != 3900:
                raise RuntimeError(f"expected 3900 demos, got {len(names)}")
            for demo_index, name in enumerate(names):
                input_group = src_data[name]
                actions = input_group["actions"]
                states = input_group["states"]
                n = len(actions)
                demo_lengths.append(n)
                old_rewards = np.asarray(input_group["rewards"])
                original_hit = np.flatnonzero(old_rewards > 0.0)
                original_first = int(original_hit[0] + 1) if len(original_hit) else None
                original_ok = original_first is not None
                original_success.append(original_ok)
                first_original.append(original_first)

                obs = env.reset_to(_payload(input_group, np.asarray(states[0])))
                current_obs = {key: np.array(value, copy=True) for key, value in obs.items()}
                output_group = dst_data.create_group(name)
                _copy_attrs(input_group, output_group)
                for key in input_group.keys():
                    if key not in {"obs", "next_obs", "actions", "rewards", "dones", "states"}:
                        input_group.copy(key, output_group)
                # h5py object copy preserves each source action value, dtype, shape and layout.
                input_group.copy("actions", output_group)
                actions_out = output_group["actions"]
                if actions_out.dtype != actions.dtype or actions_out.shape != actions.shape:
                    raise RuntimeError(f"action metadata changed for {name}")
                source_action_bytes = np.ascontiguousarray(actions[...]).tobytes()
                copied_action_bytes = np.ascontiguousarray(actions_out[...]).tobytes()
                action_digests_match &= source_action_bytes == copied_action_bytes

                obs_group = output_group.create_group("obs")
                next_group = output_group.create_group("next_obs")
                obs_datasets = {}
                next_datasets = {}
                for key in input_group["obs"].keys():
                    src_ds = input_group[f"obs/{key}"]
                    obs_datasets[key] = _create_matrix_dataset(
                        obs_group, key, n, tuple(src_ds.shape[1:]), src_ds.dtype
                    )
                    next_datasets[key] = _create_matrix_dataset(
                        next_group, key, n, tuple(src_ds.shape[1:]), src_ds.dtype
                    )
                state_ds = _create_matrix_dataset(
                    output_group, "states", n, tuple(states.shape[1:]), states.dtype
                )
                rewards_ds = output_group.create_dataset("rewards", shape=(n,), dtype=input_group["rewards"].dtype)
                dones_ds = output_group.create_dataset("dones", shape=(n,), dtype=input_group["dones"].dtype)

                first_success = None
                for index in range(n):
                    state_now = _flat_states(env)
                    if state_now.shape != tuple(state_ds.shape[1:]):
                        raise RuntimeError(f"state shape changed for {name}: {state_now.shape} vs {state_ds.shape[1:]}")
                    state_ds[index] = state_now.astype(state_ds.dtype, copy=False)
                    for key, dataset in obs_datasets.items():
                        value = np.asarray(current_obs[key])
                        if value.shape != tuple(dataset.shape[1:]):
                            raise RuntimeError(f"obs shape changed for {name}/{key}: {value.shape}")
                        dataset[index] = value.astype(dataset.dtype, copy=False)
                    obs_next, reward, done, _info = env.step(np.asarray(actions[index]))
                    obs_next = {key: np.array(value, copy=True) for key, value in obs_next.items()}
                    for key, dataset in next_datasets.items():
                        dataset[index] = np.asarray(obs_next[key]).astype(dataset.dtype, copy=False)
                    rewards_ds[index] = reward
                    dones_ds[index] = int(bool(done))
                    if first_success is None and float(reward) > 0.0:
                        first_success = index + 1
                    current_obs = obs_next
                    t = index + 1
                    if t in CHECKPOINT_ROWS:
                        old_eef = np.asarray(input_group[f"obs/{OBS_KEYS[0]}"][index], dtype=np.float64)
                        new_eef = np.asarray(obs_datasets[OBS_KEYS[0]][index], dtype=np.float64)
                        old_obj = np.asarray(input_group[f"obs/{OBS_KEYS[3]}"][index], dtype=np.float64)[:3]
                        new_obj = np.asarray(obs_datasets[OBS_KEYS[3]][index], dtype=np.float64)[:3]
                        position_errors[str(t)]["eef"].append(float(np.linalg.norm(old_eef - new_eef)))
                        position_errors[str(t)]["object"].append(float(np.linalg.norm(old_obj - new_obj)))
                replay_ok = first_success is not None
                replay_success.append(replay_ok)
                first_replay.append(first_success)
                if (demo_index + 1) % 100 == 0 or demo_index == 0:
                    print(f"resimulated {name} ({demo_index + 1}/{len(names)})", flush=True)
            dst.flush()
    finally:
        _close_env(env)
    if not action_digests_match:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("copied action arrays are not byte-identical")
    temporary.replace(OUTPUT)

    matrix = {"success_to_success": 0, "success_to_failure": 0,
              "failure_to_success": 0, "failure_to_failure": 0}
    for old, new in zip(original_success, replay_success):
        key = ("success" if old else "failure") + "_to_" + ("success" if new else "failure")
        matrix[key] += 1

    def distribution(values: list[int | None]) -> dict:
        finite = np.asarray([v for v in values if v is not None], dtype=np.float64)
        return {
            "count": int(len(finite)),
            "p10": float(np.quantile(finite, 0.10)) if len(finite) else None,
            "p50": float(np.quantile(finite, 0.50)) if len(finite) else None,
            "p90": float(np.quantile(finite, 0.90)) if len(finite) else None,
            "min": float(np.min(finite)) if len(finite) else None,
            "max": float(np.max(finite)) if len(finite) else None,
        }

    error_summary = {}
    for t, fields in position_errors.items():
        error_summary[t] = {}
        for field, values in fields.items():
            array = np.asarray(values, dtype=np.float64)
            error_summary[t][field] = {
                "count": int(len(array)),
                "p50_m": float(np.quantile(array, 0.50)),
                "p90_m": float(np.quantile(array, 0.90)),
            }
    result = {
        "source_path": str(SOURCE), "source_sha256": source_hash,
        "output_path": str(OUTPUT), "output_sha256": _sha256(OUTPUT),
        "demo_count": len(demo_lengths), "transition_count": int(sum(demo_lengths)),
        "demo_length_distribution": distribution(demo_lengths),
        "action_arrays_byte_identical": bool(action_digests_match),
        "original_success_count": int(sum(original_success)),
        "replay_success_count": int(sum(replay_success)),
        "replay_success_rate": float(np.mean(replay_success)),
        "success_confusion": matrix,
        "first_success_frame_original": distribution(first_original),
        "first_success_frame_replay": distribution(first_replay),
        "position_error_by_one_based_transition": error_summary,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r1_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def prepare_r2() -> dict:
    config_source = ROOT / "outputs/robomimic/can_mg/v20x/b1_config.json"
    config_path = OUT / "r2_config.json"
    config = json.loads(config_source.read_text())
    original = json.loads(config_source.read_text())
    config["train"]["data"] = str(OUTPUT)
    config["experiment"]["name"] = "v20y-can-mg-resim-bc-seed0"
    # Prove that these are the only two config edits.
    if config["train"]["output_dir"] != original["train"]["output_dir"]:
        raise AssertionError("unexpected output_dir change")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    changed_paths = []

    def walk(a, b, prefix=""):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                walk(a.get(key), b.get(key), f"{prefix}.{key}" if prefix else key)
        elif isinstance(a, list) and isinstance(b, list):
            if a != b:
                changed_paths.append(prefix)
        elif a != b:
            changed_paths.append(prefix)

    walk(original, config)
    expected = ["experiment.name", "train.data"]
    if changed_paths != expected:
        raise RuntimeError(f"R2 config changed paths {changed_paths}, expected {expected}")
    result = {
        "config_source": str(config_source), "config_path": str(config_path),
        "changed_paths": changed_paths, "data_path": str(OUTPUT),
        "data_sha256": _sha256(OUTPUT), "experiment_name": config["experiment"]["name"],
        "output_dir_unchanged": config["train"]["output_dir"],
    }
    (OUT / "r2_metadata.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def summarize_r2() -> dict:
    run_root = ROOT / "outputs/robomimic/can_mg/v20x/runs/v20y-can-mg-resim-bc-seed0"
    logs = sorted(run_root.glob("*/logs/log.txt"))
    if len(logs) != 1:
        raise RuntimeError(f"expected one robomimic log, found {logs}")
    log_path = logs[0]
    content = log_path.read_text(errors="replace")
    pattern = re.compile(
        r"Epoch\s+(\d+) Rollouts took .*?with results:\s*\nEnv:.*?\n(\{.*?\})",
        re.DOTALL,
    )
    curve = []
    for match in pattern.finditer(content):
        epoch = int(match.group(1))
        values = json.loads(match.group(2))
        if "Success_Rate" in values:
            curve.append({"epoch": epoch, "success": float(values["Success_Rate"])})
    if len(curve) != 20:
        raise RuntimeError(f"expected 20 evaluation rows, found {len(curve)} in {log_path}")
    curve.sort(key=lambda row: row["epoch"])
    best = max(curve, key=lambda row: row["success"])
    last_three = curve[-3:]
    summary = {
        "robomimic_version": importlib.metadata.version("robomimic"),
        "log_path": str(log_path), "evaluations": curve,
        "best_success": best["success"], "best_epoch": best["epoch"],
        "last_three_mean": sum(row["success"] for row in last_three) / 3.0,
        "last_three": last_three,
    }
    (OUT / "r2_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary


def verify_output() -> dict:
    if not OUTPUT.is_file():
        raise FileNotFoundError(OUTPUT)
    source_hash, output_hash = _sha256(SOURCE), _sha256(OUTPUT)
    total = 0
    demos = 0
    action_match = True
    schema_match = True
    with h5py.File(SOURCE, "r") as src, h5py.File(OUTPUT, "r") as out:
        names = sorted(src["data"].keys(), key=_demo_sort)
        if names != sorted(out["data"].keys(), key=_demo_sort):
            raise RuntimeError("demo list differs")
        for name in names:
            a, b = src[f"data/{name}"], out[f"data/{name}"]
            demos += 1
            total += len(a["actions"])
            aa, bb = a["actions"], b["actions"]
            action_match &= aa.dtype == bb.dtype and aa.shape == bb.shape and np.array_equal(aa[...], bb[...])
            schema_match &= all(k in b for k in ("obs", "next_obs", "actions", "rewards", "dones", "states"))
            for attr in ("model_file", "num_samples"):
                if attr in a.attrs and attr not in b.attrs:
                    schema_match = False
                elif attr in a.attrs and not np.array_equal(np.asarray(a.attrs[attr]), np.asarray(b.attrs[attr])):
                    schema_match = False
    result = {"source_sha256": source_hash, "output_sha256": output_hash,
              "demos": demos, "transitions": total,
              "action_arrays_byte_identical": bool(action_match),
              "required_schema_and_attrs_present": bool(schema_match)}
    if not action_match or not schema_match:
        raise RuntimeError(f"output verification failed: {result}")
    (OUT / "r1_verify.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("gate", "resim", "verify", "prepare-r2", "summarize-r2"))
    args = parser.parse_args()
    {"gate": gate, "resim": resimulate, "verify": verify_output,
     "prepare-r2": prepare_r2, "summarize-r2": summarize_r2}[args.stage]()


if __name__ == "__main__":
    main()
