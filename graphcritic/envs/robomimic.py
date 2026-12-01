"""QC-aligned access to robomimic MH low-dimensional demonstrations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from graphcritic.types import TransitionSet


OBS_KEYS = (
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "object",
)
TRANSPORT_OBS_KEYS = (
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "robot1_eef_pos",
    "robot1_eef_quat",
    "robot1_gripper_qpos",
    "object",
)
SKILLS = {"better": 0, "okay": 1, "worse": 2}


def observation_keys_for_task(task: str) -> tuple[str, ...]:
    """Return the recorded low-dimensional sensor order for a robomimic task."""
    return TRANSPORT_OBS_KEYS if task == "transport" else OBS_KEYS


def make_dqc_absorbing_goal_arrays(
    rewards: np.ndarray,
    demo_offsets: np.ndarray,
    *,
    success_by_demo: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build DQC's compact, absorbing-success arrays for robomimic transitions.

    Robomimic reward row ``j`` records success after action ``a_j``. The
    corresponding first goal observation is therefore row ``j + 1``. The
    returned vectors preserve the input transition-row order and length.
    """
    rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
    offsets = np.asarray(demo_offsets, dtype=np.int64)
    if offsets.ndim != 1 or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(rewards):
        raise ValueError("demo_offsets must span the complete flattened reward vector")
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("demonstration offsets must be strictly increasing")
    if success_by_demo is not None:
        success_by_demo = np.asarray(success_by_demo, dtype=np.bool_).reshape(-1)
        if success_by_demo.shape != (len(offsets) - 1,):
            raise ValueError("success_by_demo must have one boolean per demonstration")

    n = len(rewards)
    masks = np.ones(n, dtype=np.float32)
    terminals = np.zeros(n, dtype=np.float32)
    valids = np.ones(n, dtype=np.float32)
    goal_state_rows = np.empty(len(offsets) - 1, dtype=np.int64)
    first_reward_rows = np.full(len(offsets) - 1, -1, dtype=np.int64)
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(offsets[:-1], offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        terminals[hi - 1] = 1.0
        valids[hi - 1] = 0.0
        hits = np.flatnonzero(rewards[lo:hi] > 0.0)
        if success_by_demo is not None and not success_by_demo[demo_id]:
            hits = np.empty(0, dtype=np.int64)
        if len(hits):
            first_reward = lo + int(hits[0])
            first_reward_rows[demo_id] = first_reward
            # If success is reported on the final action, the goal observation
            # is the terminal-only observation after the flattened rows.
            goal = min(first_reward + 1, hi)
        else:
            goal = hi
        goal_state_rows[demo_id] = goal
        if goal < hi:
            masks[goal:hi] = 0.0

    return {
        "masks": masks,
        "terminals": terminals,
        "valids": valids,
        "goal_state_rows": goal_state_rows,
        "first_reward_rows": first_reward_rows,
    }


def absorbing_goal_costs(rewards: np.ndarray, demo_offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return C0(s_t)=max(0, g_i-t) and each demo's first goal row g_i."""
    rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
    offsets = np.asarray(demo_offsets, dtype=np.int64)
    arrays = make_dqc_absorbing_goal_arrays(rewards, offsets)
    goal_rows = arrays["goal_state_rows"]
    costs = np.empty(len(rewards), dtype=np.float32)
    for demo_id, (lo_raw, hi_raw) in enumerate(zip(offsets[:-1], offsets[1:])):
        lo, hi = int(lo_raw), int(hi_raw)
        goal = int(goal_rows[demo_id])
        rows = np.arange(lo, hi, dtype=np.int64)
        costs[lo:hi] = np.maximum(0, goal - rows).astype(np.float32)
    return costs, goal_rows


@dataclass(frozen=True)
class RobomimicMG:
    """Row-aligned Can MG data, optionally backed by read-only memmaps."""

    task: str
    env_name: str
    path: Path
    dataset_id: str
    observations: np.ndarray
    next_observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    raw_terminals: np.ndarray
    source_demo: np.ndarray
    demo_names: tuple[str, ...]
    demo_offsets: np.ndarray
    demo_lengths: np.ndarray
    env_meta: dict


def _write_npy_memmap(path: Path, values: np.ndarray) -> np.memmap:
    array = np.asarray(values)
    mapped = np.lib.format.open_memmap(path, mode="w+", dtype=array.dtype, shape=array.shape)
    mapped[...] = array
    mapped.flush()
    return mapped


def load_robomimic_mg(
    task: str = "can",
    path: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> RobomimicMG:
    """Load the sparse machine-generated robomimic low-dimensional dataset.

    When ``cache_dir`` is provided, flattened arrays are written once as NPY
    files and subsequent loads use read-only memory maps.
    """
    if task != "can":
        raise ValueError("the v2.0w MG workflow supports Can only")
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - bench environment only
        raise RuntimeError("robomimic MG loading requires h5py") from exc
    selected = Path(path) if path is not None else (
        Path.home() / ".robomimic" / task / "mg" / "low_dim_sparse_v15.hdf5"
    )
    selected = selected.expanduser().resolve()
    if not selected.is_file():
        raise FileNotFoundError(selected)
    digest = _sha256(selected)
    dataset_id = f"robomimic:{task}-mg-low_dim:{digest}"
    cache = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None

    def load_cached(meta: dict) -> RobomimicMG:
        arrays = {
            key: np.load(cache / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            for key in ("observations", "next_observations", "actions", "rewards", "raw_terminals", "source_demo")
        }
        lengths = np.asarray(meta["demo_lengths"], dtype=np.int64)
        offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        return RobomimicMG(
            task=task, env_name=f"{task}-mg-low_dim", path=selected,
            dataset_id=dataset_id, observations=arrays["observations"],
            next_observations=arrays["next_observations"], actions=arrays["actions"],
            rewards=arrays["rewards"], raw_terminals=arrays["raw_terminals"],
            source_demo=arrays["source_demo"], demo_names=tuple(meta["demo_names"]),
            demo_offsets=offsets, demo_lengths=lengths, env_meta=meta["env_meta"],
        )

    if cache is not None:
        meta_path = cache / "dataset.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("dataset_sha256") == digest and all(
                (cache / f"{key}.npy").is_file() for key in
                ("observations", "next_observations", "actions", "rewards", "raw_terminals", "source_demo")
            ):
                return load_cached(meta)

    with h5py.File(selected, "r") as source:
        data_group = source["data"]
        names = sorted(data_group.keys(), key=lambda name: int(name.removeprefix("demo_")))
        env_meta = json.loads(data_group.attrs["env_args"])
        lengths = np.asarray([len(data_group[name]["actions"]) for name in names], dtype=np.int64)
        if not len(names) or np.any(lengths <= 0):
            raise ValueError("Can MG file contains no non-empty demonstrations")
        offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        n = int(offsets[-1])
        shapes = {
            "observations": (n, 23), "next_observations": (n, 23),
            "actions": (n, 7), "rewards": (n,), "raw_terminals": (n,),
            "source_demo": (n,),
        }
        dtypes = {"observations": np.float32, "next_observations": np.float32,
                  "actions": np.float32, "rewards": np.float32,
                  "raw_terminals": np.bool_, "source_demo": np.int32}
        if cache is None:
            arrays = {key: np.empty(shape, dtype=dtypes[key]) for key, shape in shapes.items()}
        else:
            cache.mkdir(parents=True, exist_ok=True)
            arrays = {
                key: np.lib.format.open_memmap(cache / f"{key}.npy", mode="w+", dtype=dtypes[key], shape=shape)
                for key, shape in shapes.items()
            }
        for demo_id, (name, lo_raw, hi_raw) in enumerate(zip(names, offsets[:-1], offsets[1:], strict=True)):
            lo, hi = int(lo_raw), int(hi_raw)
            group = data_group[name]
            for output_name, h5_group in (("observations", "obs"), ("next_observations", "next_obs")):
                arrays[output_name][lo:hi] = np.concatenate(
                    [np.asarray(group[f"{h5_group}/{key}"], dtype=np.float32) for key in OBS_KEYS], axis=-1
                )
            arrays["actions"][lo:hi] = np.asarray(group["actions"], dtype=np.float32)
            arrays["rewards"][lo:hi] = np.asarray(group["rewards"], dtype=np.float32).reshape(-1)
            arrays["raw_terminals"][lo:hi] = np.asarray(group["dones"], dtype=np.bool_).reshape(-1)
            arrays["source_demo"][lo:hi] = demo_id
            if any(len(arrays[key][lo:hi]) != hi - lo for key in arrays):
                raise ValueError(f"{name} contains misaligned transition fields")
        if cache is not None:
            for array in arrays.values():
                array.flush()

    meta = {
        "schema_version": "robomimic_v20w_can_mg_flat_v1", "dataset_sha256": digest,
        "dataset_id": dataset_id, "task": task, "dataset_type": "mg",
        "env_name": f"{task}-mg-low_dim", "demo_names": names,
        "demo_lengths": lengths.tolist(), "row_count": int(offsets[-1]),
        "env_meta": env_meta,
    }
    if cache is not None:
        (cache / "dataset.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return load_cached(meta)
    return RobomimicMG(
        task=task, env_name=f"{task}-mg-low_dim", path=selected,
        dataset_id=dataset_id, observations=arrays["observations"],
        next_observations=arrays["next_observations"], actions=arrays["actions"],
        rewards=arrays["rewards"], raw_terminals=arrays["raw_terminals"],
        source_demo=arrays["source_demo"], demo_names=tuple(names),
        demo_offsets=offsets, demo_lengths=lengths, env_meta=env_meta,
    )


@dataclass(frozen=True)
class RobomimicMH:
    task: str
    env_name: str
    path: Path
    dataset_id: str
    observations: np.ndarray
    next_observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray
    transitions: TransitionSet
    source_demo: np.ndarray
    worker_skill: np.ndarray
    demo_names: tuple[str, ...]
    demo_skill: np.ndarray
    demo_offsets: np.ndarray
    demo_lengths: np.ndarray


@dataclass(frozen=True)
class RobomimicTaskData:
    """Generic row-aligned low-dimensional data for newly supported tasks."""

    task: str
    dataset_type: str
    env_name: str
    path: Path
    dataset_id: str
    observations: np.ndarray
    next_observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray
    source_demo: np.ndarray
    demo_names: tuple[str, ...]
    demo_offsets: np.ndarray
    demo_lengths: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_robomimic_task(
    task: str,
    dataset_type: str,
    path: str | Path | None = None,
    *,
    cache_dir: str | Path,
) -> RobomimicTaskData:
    """Load supported low-dimensional robomimic tasks into read-only NPY memmaps."""
    supported = {"can": {"mh"}, "square": {"mh"}, "transport": {"mh", "ph"}, "tool_hang": {"ph"}}
    if dataset_type not in supported.get(task, set()):
        raise ValueError("supported task/data pairs are Can MH, Square MH, Transport MH/PH, and Tool Hang PH")
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - bench environment only
        raise RuntimeError("robomimic loading requires h5py") from exc

    selected = Path(path) if path is not None else (
        Path.home() / ".robomimic" / task / dataset_type / "low_dim_v15.hdf5"
    )
    selected = selected.expanduser().resolve()
    if not selected.is_file():
        raise FileNotFoundError(selected)
    digest = _sha256(selected)
    dataset_id = f"robomimic:{task}-{dataset_type}-low_dim:{digest}"
    keys = observation_keys_for_task(task)
    cache = Path(cache_dir).expanduser().resolve()
    with h5py.File(selected, "r") as source:
        demos = tuple(sorted(source["data"].keys(), key=lambda name: int(name.removeprefix("demo_"))))
        lengths = np.asarray([source[f"data/{name}/actions"].shape[0] for name in demos], dtype=np.int64)
        if not demos or np.any(lengths <= 0):
            raise ValueError("robomimic dataset must contain nonempty demonstrations")
        offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        n_rows = int(offsets[-1])
        first = source[f"data/{demos[0]}"]
        obs_dim = sum(int(first[f"obs/{key}"].shape[-1]) for key in keys)
        action_dim = int(first["actions"].shape[-1])
        cache.mkdir(parents=True, exist_ok=True)
        meta_path = cache / "dataset.json"
        array_names = ("observations", "next_observations", "actions", "rewards", "terminals", "source_demo")
        expected_meta = {
            "dataset_sha256": digest, "dataset_id": dataset_id, "demo_names": list(demos),
            "demo_lengths": lengths.tolist(), "observation_keys": list(keys),
            "observation_dim": obs_dim, "action_dim": action_dim,
        }
        cached = False
        if meta_path.is_file():
            try:
                cached = json.loads(meta_path.read_text(encoding="utf-8")) == expected_meta and all(
                    (cache / f"{name}.npy").is_file() for name in array_names
                )
            except (OSError, ValueError):
                cached = False
        if cached:
            arrays = {
                name: np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                for name in array_names
            }
        else:
            shapes = {
                "observations": (n_rows, obs_dim), "next_observations": (n_rows, obs_dim),
                "actions": (n_rows, action_dim), "rewards": (n_rows,), "terminals": (n_rows,),
                "source_demo": (n_rows,),
            }
            arrays = {
                name: np.lib.format.open_memmap(
                    cache / f"{name}.npy", mode="w+",
                    dtype=np.int32 if name == "source_demo" else np.float32, shape=shape,
                )
                for name, shape in shapes.items()
            }
            for demo_id, (name, lo_raw, hi_raw) in enumerate(zip(demos, offsets[:-1], offsets[1:])):
                lo, hi = int(lo_raw), int(hi_raw)
                group = source[f"data/{name}"]
                obs = np.concatenate([np.asarray(group[f"obs/{key}"]) for key in keys], axis=-1)
                nxt = np.concatenate([np.asarray(group[f"next_obs/{key}"]) for key in keys], axis=-1)
                actions = np.asarray(group["actions"])
                rewards = np.asarray(group["rewards"]).reshape(-1)
                terminals = np.asarray(group["dones"]).reshape(-1)
                if any(len(value) != hi - lo for value in (obs, nxt, actions, rewards, terminals)):
                    raise ValueError(f"{name} has misaligned low-dimensional arrays")
                arrays["observations"][lo:hi] = obs
                arrays["next_observations"][lo:hi] = nxt
                arrays["actions"][lo:hi] = actions
                arrays["rewards"][lo:hi] = rewards
                arrays["terminals"][lo:hi] = terminals
                arrays["source_demo"][lo:hi] = demo_id
            for array in arrays.values():
                array.flush()
            meta_tmp = meta_path.with_suffix(".json.tmp")
            meta_tmp.write_text(json.dumps(expected_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            meta_tmp.replace(meta_path)
            arrays = {
                name: np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                for name in array_names
            }
    return RobomimicTaskData(
        task=task, dataset_type=dataset_type, env_name=f"{task}-{dataset_type}-low_dim",
        path=selected, dataset_id=dataset_id, observations=arrays["observations"],
        next_observations=arrays["next_observations"], actions=arrays["actions"],
        rewards=arrays["rewards"], terminals=arrays["terminals"], source_demo=arrays["source_demo"],
        demo_names=demos, demo_offsets=offsets, demo_lengths=lengths,
    )


def _skill_by_demo(source, demo_names: list[str]) -> np.ndarray:
    labels: dict[str, int] = {}
    for skill, value in SKILLS.items():
        names = source[f"mask/{skill}"][:]
        for raw in names:
            name = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            if name in labels:
                raise ValueError(f"demonstration {name} appears in multiple worker-skill masks")
            labels[name] = value
    missing = sorted(set(demo_names) - labels.keys())
    extra = sorted(labels.keys() - set(demo_names))
    if missing or extra:
        raise ValueError(f"worker masks do not partition demonstrations (missing={missing}, extra={extra})")
    return np.asarray([labels[name] for name in demo_names], dtype=np.int8)


def load_robomimic_mh(task: str, path: str | Path | None = None) -> RobomimicMH:
    """Load Can or Square MH rows in the exact QC flattened HDF5 order."""
    if task not in {"can", "square"}:
        raise ValueError("v2.0 supports only robomimic Can and Square")
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - bench environment only
        raise RuntimeError("robomimic MH loading requires h5py") from exc
    selected = Path(path) if path is not None else Path.home() / ".robomimic" / task / "mh" / "low_dim_v15.hdf5"
    selected = selected.expanduser().resolve()
    if not selected.is_file():
        raise FileNotFoundError(selected)
    env_name = f"{task}-mh-low_dim"
    obs_parts: list[np.ndarray] = []
    next_parts: list[np.ndarray] = []
    action_parts: list[np.ndarray] = []
    reward_parts: list[np.ndarray] = []
    terminal_parts: list[np.ndarray] = []
    source_ids: list[np.ndarray] = []
    lengths: list[int] = []
    with h5py.File(selected, "r") as source:
        demos = sorted(source["data"].keys(), key=lambda name: int(name.removeprefix("demo_")))
        demo_skill = _skill_by_demo(source, demos)
        for demo_id, name in enumerate(demos):
            group = source[f"data/{name}"]
            obs = np.concatenate([np.asarray(group[f"obs/{key}"]) for key in OBS_KEYS], axis=-1).astype(np.float32)
            nxt = np.concatenate([np.asarray(group[f"next_obs/{key}"]) for key in OBS_KEYS], axis=-1).astype(np.float32)
            action = np.asarray(group["actions"], dtype=np.float32)
            reward = np.asarray(group["rewards"], dtype=np.float32).reshape(-1)
            terminal = np.asarray(group["dones"], dtype=np.bool_).reshape(-1)
            length = len(action)
            if length == 0 or any(len(value) != length for value in (obs, nxt, reward, terminal)):
                raise ValueError(f"{name} has empty or misaligned transition arrays")
            obs_parts.append(obs)
            next_parts.append(nxt)
            action_parts.append(action)
            reward_parts.append(reward)
            terminal_parts.append(terminal)
            source_ids.append(np.full(length, demo_id, dtype=np.int32))
            lengths.append(length)
    observations = np.concatenate(obs_parts)
    next_observations = np.concatenate(next_parts)
    actions = np.concatenate(action_parts)
    rewards = np.concatenate(reward_parts)
    terminals = np.concatenate(terminal_parts)
    source_demo = np.concatenate(source_ids)
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    offsets = np.r_[0, np.cumsum(lengths_arr, dtype=np.int64)]

    # Delegate terminal segmentation and success_cur semantics to the existing
    # adapter also used by Graph Critic's QC alignment tools.
    # QC installs its own regular `envs` package, which takes precedence over
    # this repository's namespace-package directory on sys.path. Load the
    # shared, repository adapter by file path so callers remain insensitive
    # to whichever fork's `envs` package was imported first.
    adapter_path = Path(__file__).resolve().parents[2] / "envs" / "robomimic.py"
    spec = importlib.util.spec_from_file_location("_graphcritic_root_robomimic_adapter", adapter_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load QC-alignment adapter at {adapter_path}")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    transitions, dataset_id = adapter.load_robomimic_transitions(env_name, selected)
    if transitions.n_rows != len(observations):
        raise ValueError("robomimic transition adapter changed the QC row count")
    if not np.array_equal(transitions.feat, observations) or not np.array_equal(transitions.next_feat, next_observations):
        raise ValueError("robomimic adapter row order differs from QC observations")
    if not np.array_equal(transitions.action, actions) or not np.array_equal(transitions.terminal, terminals):
        raise ValueError("robomimic adapter row order differs from QC actions or terminals")
    if not np.array_equal(transitions.success, rewards > 0.0):
        raise ValueError("robomimic adapter success rows differ from QC rewards")
    worker_skill = demo_skill[source_demo]
    return RobomimicMH(
        task=task,
        env_name=env_name,
        path=selected,
        dataset_id=dataset_id,
        observations=observations,
        next_observations=next_observations,
        actions=actions,
        rewards=rewards,
        terminals=terminals,
        transitions=transitions,
        source_demo=source_demo,
        worker_skill=worker_skill,
        demo_names=tuple(demos),
        demo_skill=demo_skill,
        demo_offsets=offsets,
        demo_lengths=lengths_arr,
    )


def pose_error_against_simulator(data: RobomimicMH, *, samples_per_demo: int = 4, seed: int = 0) -> dict:
    """Compare object pose observations with observations regenerated from HDF5 simulator states."""
    try:
        import h5py
        from robomimic.utils import env_utils as EnvUtils
        from robomimic.utils import file_utils as FileUtils
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pose validation requires the bench robomimic environment") from exc
    rng = np.random.default_rng(seed)
    sample_rows: list[tuple[int, int]] = []
    for demo_id, length in enumerate(data.demo_lengths):
        count = min(int(samples_per_demo), int(length))
        selected = np.sort(rng.choice(int(length), size=count, replace=False))
        sample_rows.extend((demo_id, int(index)) for index in selected)
    metadata = FileUtils.get_env_metadata_from_dataset(str(data.path))
    env = EnvUtils.create_env_from_metadata(env_meta=metadata, render=False, render_offscreen=False)
    pos_errors: list[float] = []
    quat_errors: list[float] = []
    try:
        with h5py.File(data.path, "r") as source:
            selected_by_demo: dict[int, list[int]] = {}
            for demo_id, index in sample_rows:
                selected_by_demo.setdefault(demo_id, []).append(index)
            for demo_id, indices in selected_by_demo.items():
                group = source[f"data/{data.demo_names[demo_id]}"]
                states = group["states"]
                model = group.attrs["model_file"]
                initial_state = {"states": np.asarray(states[0]), "model": model}
                episode_meta = group.attrs.get("ep_meta")
                if episode_meta is not None:
                    initial_state["ep_meta"] = episode_meta
                env.reset()
                initial_obs_raw = env.reset_to(initial_state)
                # robomimic may return views into simulator-owned arrays;
                # preserve the demo's state-0 observation before loading
                # another saved state into the same environment.
                initial_obs = {key: np.array(value, copy=True) for key, value in initial_obs_raw.items()}
                for index in sorted(indices):
                    # Playback applies the demo XML once, then restores each
                    # saved state in that same simulator model.
                    obs = initial_obs if index == 0 else env.reset_to({"states": np.asarray(states[index])})
                    observed_pose = np.asarray(group[f"obs/object"][index], dtype=np.float64)[:7]
                    simulated_pose = np.asarray(obs["object"], dtype=np.float64)[:7]
                    pos_errors.append(float(np.linalg.norm(observed_pose[:3] - simulated_pose[:3])))
                    qa = observed_pose[3:] / max(np.linalg.norm(observed_pose[3:]), 1e-12)
                    qb = simulated_pose[3:] / max(np.linalg.norm(simulated_pose[3:]), 1e-12)
                    quat_errors.append(float(2.0 * np.arccos(np.clip(abs(float(np.dot(qa, qb))), 0.0, 1.0))))
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()
        else:
            nested_env = getattr(env, "env", None)
            nested_close = getattr(nested_env, "close", None)
            if callable(nested_close):
                nested_close()
    return {
        "sample_count": len(sample_rows),
        "position_error_m_p50": float(np.quantile(pos_errors, 0.50)),
        "position_error_m_max": float(np.max(pos_errors)),
        "quaternion_error_rad_p50": float(np.quantile(quat_errors, 0.50)),
        "quaternion_error_rad_max": float(np.max(quat_errors)),
    }
