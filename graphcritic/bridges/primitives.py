"""Extraction of single-cube placement primitives for Graph Critic v1.9."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from graphcritic.bridges.layout_graph import GRID_M, layout_from_state
from graphcritic.envs.ogbench_cube import split_observation


@dataclass(frozen=True)
class CubePrimitive:
    primitive_id: int
    episode_id: int
    raw_start: int
    raw_end: int
    cube: int
    start_cell: tuple[int, int]
    end_cell: tuple[int, int]
    start_support: int
    end_support: int
    length_frames: int
    path_xy: np.ndarray
    actions: np.ndarray
    start_qpos: np.ndarray
    start_qvel: np.ndarray
    start_objects: np.ndarray
    end_objects: np.ndarray
    end_target_xy: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_cube_primitives(
    dataset_path: str | Path,
    out_dir: str | Path,
    *,
    grid_m: float = GRID_M,
    moved_min_m: float = 0.02,
    stationary_max_m: float = 0.01,
) -> dict[str, Any]:
    """Split episodes at gripper release events and retain one-cube moves.

    A release is a frame transition from contact to no contact. The first
    segment starts at its episode's first observation; subsequent segments
    start at the preceding release frame. Actions are saved for the exact
    half-open transition interval ``[raw_start, raw_end)``.
    """
    path = Path(dataset_path).expanduser().resolve()
    with np.load(path, allow_pickle=False) as archive:
        required = {"observations", "actions", "terminals", "qpos", "qvel"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"dataset is missing replay fields: {sorted(missing)}")
        obs = np.asarray(archive["observations"], dtype=np.float32)
        actions = np.asarray(archive["actions"], dtype=np.float32)
        terminals = np.asarray(archive["terminals"], dtype=bool)
        qpos = np.asarray(archive["qpos"], dtype=np.float32)
        qvel = np.asarray(archive["qvel"], dtype=np.float32)
    if not (len(obs) == len(actions) == len(terminals) == len(qpos) == len(qvel)):
        raise ValueError("observations/actions/terminals/qpos/qvel must be row-aligned")
    if obs.ndim != 2 or obs.shape[1] != 37 or qpos.ndim != 2 or qpos.shape[1] != 28 or qvel.ndim != 2 or qvel.shape[1] != 26:
        raise ValueError("cube-double v1.9 expects observation/qpos/qvel dimensions 37/28/26")
    if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(actions)):
        raise ValueError("dataset observations and actions must be finite")
    _, objects = split_observation(obs)
    ep_ends = np.flatnonzero(terminals)
    if not len(ep_ends) or ep_ends[-1] != len(obs) - 1:
        raise ValueError("each archived episode must end with a terminal observation")
    ep_starts = np.r_[0, ep_ends[:-1] + 1]
    primitives: list[CubePrimitive] = []
    release_raw_states: list[int] = []
    release_boundary_raw_states: list[int] = []
    release_episode_ids: list[int] = []
    release_count = 0
    discarded_two = 0
    discarded_none = 0
    discarded_ambiguous = 0
    raw_primitive_rows: list[dict[str, int]] = []
    for episode, (ep_start, ep_end) in enumerate(zip(ep_starts, ep_ends, strict=True)):
        ep_start, ep_end = int(ep_start), int(ep_end)
        contact = obs[ep_start : ep_end + 1, 18] > 0.5
        local_release = np.flatnonzero(contact[:-1] & ~contact[1:]) + 1
        release_count += len(local_release)
        release_raw_states.extend((ep_start + local_release).astype(int).tolist())
        release_boundary_raw_states.extend((ep_start + local_release - 1).astype(int).tolist())
        release_episode_ids.extend([int(episode)] * len(local_release))
        endpoints = local_release
        segment_start = ep_start
        for local_end in endpoints:
            segment_end = ep_start + int(local_end)
            if segment_end <= segment_start:
                segment_start = segment_end
                continue
            segment_objects = objects[segment_start : segment_end + 1]
            net = np.linalg.norm(segment_objects[-1, :, :3] - segment_objects[0, :, :3], axis=1)
            max_excursion = np.max(
                np.linalg.norm(segment_objects[:, :, :3] - segment_objects[0:1, :, :3], axis=2),
                axis=0,
            )
            moved = np.flatnonzero(net >= float(moved_min_m))
            stationary = np.flatnonzero(max_excursion < float(stationary_max_m))
            if len(moved) == 0:
                discarded_none += 1
            elif len(moved) == 2:
                discarded_two += 1
            elif len(moved) == 1 and len(stationary) == 1 and int(stationary[0]) != int(moved[0]):
                cube = int(moved[0])
                start_layout = layout_from_state(
                    segment_objects[0], bool(obs[segment_start, 18] > 0.5), obs[segment_start, 12:15]
                )
                end_layout = layout_from_state(
                    segment_objects[-1], bool(obs[segment_end, 18] > 0.5), obs[segment_end, 12:15]
                )
                primitive_id = len(primitives)
                primitive = CubePrimitive(
                    primitive_id=primitive_id,
                    episode_id=int(episode),
                    raw_start=int(segment_start),
                    raw_end=int(segment_end),
                    cube=cube,
                    start_cell=start_layout[cube][:2],
                    end_cell=end_layout[cube][:2],
                    start_support=int(start_layout[cube][2]),
                    end_support=int(end_layout[cube][2]),
                    length_frames=int(segment_end - segment_start),
                    path_xy=np.asarray(segment_objects[:, cube, :2], dtype=np.float32),
                    actions=np.asarray(actions[segment_start:segment_end], dtype=np.float32),
                    start_qpos=np.asarray(qpos[segment_start], dtype=np.float32),
                    start_qvel=np.asarray(qvel[segment_start], dtype=np.float32),
                    start_objects=np.asarray(segment_objects[0], dtype=np.float32),
                    end_objects=np.asarray(segment_objects[-1], dtype=np.float32),
                    end_target_xy=np.asarray(segment_objects[-1, cube, :2], dtype=np.float32),
                )
                primitives.append(primitive)
                raw_primitive_rows.append({"episode_id": int(episode), "start": int(segment_start), "end": int(segment_end)})
            else:
                discarded_ambiguous += 1
            segment_start = segment_end
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    path_offsets = np.zeros(len(primitives) + 1, dtype=np.int64)
    action_offsets = np.zeros(len(primitives) + 1, dtype=np.int64)
    for i, primitive in enumerate(primitives):
        path_offsets[i + 1] = path_offsets[i] + len(primitive.path_xy)
        action_offsets[i + 1] = action_offsets[i] + len(primitive.actions)
    def stack(name, shape, dtype):
        if not primitives:
            return np.empty((0,) + shape, dtype=dtype)
        return np.asarray([getattr(p, name) for p in primitives], dtype=dtype)
    np.savez_compressed(
        output / "primitives.npz",
        primitive_id=np.arange(len(primitives), dtype=np.int32),
        episode_id=stack("episode_id", (), np.int32),
        raw_start=stack("raw_start", (), np.int64),
        raw_end=stack("raw_end", (), np.int64),
        cube=stack("cube", (), np.uint8),
        start_cell=stack("start_cell", (2,), np.int32),
        end_cell=stack("end_cell", (2,), np.int32),
        start_support=stack("start_support", (), np.uint8),
        end_support=stack("end_support", (), np.uint8),
        length_frames=stack("length_frames", (), np.int32),
        path_offsets=path_offsets,
        path_xy=np.concatenate([p.path_xy for p in primitives], axis=0) if primitives else np.empty((0, 2), np.float32),
        action_offsets=action_offsets,
        actions=np.concatenate([p.actions for p in primitives], axis=0) if primitives else np.empty((0, 5), np.float32),
        start_qpos=stack("start_qpos", (28,), np.float32),
        start_qvel=stack("start_qvel", (26,), np.float32),
        start_objects=stack("start_objects", (2, 7), np.float32),
        end_objects=stack("end_objects", (2, 7), np.float32),
        end_target_xy=stack("end_target_xy", (2,), np.float32),
        release_raw_state_ids=np.asarray(release_raw_states, dtype=np.int64),
        release_boundary_raw_state_ids=np.asarray(release_boundary_raw_states, dtype=np.int64),
        release_episode_id=np.asarray(release_episode_ids, dtype=np.int32),
        raw_state_to_graph_state=_raw_state_to_graph_state(terminals),
    )
    lengths = np.asarray([p.length_frames for p in primitives], dtype=np.float64)
    distances = np.asarray([
        np.linalg.norm(p.end_objects[p.cube, :2] - p.start_objects[p.cube, :2]) for p in primitives
    ], dtype=np.float64)
    five_frame_deltas = []
    for ep_start, ep_end in zip(ep_starts, ep_ends, strict=True):
        episode_objects = objects[int(ep_start) : int(ep_end) + 1, :, :3]
        if len(episode_objects) > 5:
            five_frame_deltas.append(np.abs(episode_objects[5:] - episode_objects[:-5]))
    if five_frame_deltas:
        delta = np.concatenate(five_frame_deltas, axis=0)
        q999 = np.quantile(delta, 0.999, axis=0)
        threshold = 0.05 * q999
        moving_by_cube = np.any(delta > threshold[None, :, :], axis=2)
        simultaneous_fraction = float(np.mean(np.all(moving_by_cube, axis=1)))
        movement_window_count = int(len(moving_by_cube))
        simultaneous_threshold_m = threshold.tolist()
    else:
        simultaneous_fraction = 0.0
        movement_window_count = 0
        simultaneous_threshold_m = np.zeros((2, 3), dtype=np.float64).tolist()
    by_cube = {str(cube): int(sum(p.cube == cube for p in primitives)) for cube in range(2)}
    result: dict[str, Any] = {
        "spec_version": "v1.9",
        "dataset": str(path),
        "dataset_sha256": _sha256(path),
        "episodes": int(len(ep_ends)),
        "release_events": int(release_count),
        "accepted_primitives": int(len(primitives)),
        "primitives_by_cube": by_cube,
        "discarded_segments": {
            "both_cubes_moved": int(discarded_two),
            "no_cube_moved": int(discarded_none),
            "ambiguous_or_failed_single_move_rule": int(discarded_ambiguous),
        },
        "primitive_length_frames": {
            "p10": float(np.quantile(lengths, .1)) if len(lengths) else None,
            "p50": float(np.quantile(lengths, .5)) if len(lengths) else None,
            "p90": float(np.quantile(lengths, .9)) if len(lengths) else None,
        },
        "transport_distance_m_p50": float(np.median(distances)) if len(distances) else None,
        "simultaneous_movement_windows": {
            "method": "five-frame absolute XYZ displacement > 0.05 * per-cube-axis p99.9 displacement",
            "threshold_m_by_cube_xyz": simultaneous_threshold_m,
            "window_count": movement_window_count,
            "both_cubes_moving_fraction": simultaneous_fraction,
        },
        "grid_m": float(grid_m),
        "move_threshold_m": float(moved_min_m),
        "stationary_threshold_m": float(stationary_max_m),
        "release_definition": "obs[t,18]>0.5 and obs[t+1,18]<=0.5; release node is t, post-release layout is read at t+1",
        "action_alignment": "actions[raw_start:raw_end] replays states raw_start through raw_end",
    }
    (output / "primitives.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _raw_state_to_graph_state(terminals: np.ndarray) -> np.ndarray:
    term = np.asarray(terminals, dtype=bool)
    result = np.full(len(term), -1, dtype=np.int64)
    current = np.flatnonzero(~term)
    terminal = np.flatnonzero(term)
    result[current] = np.arange(len(current), dtype=np.int64)
    result[terminal] = len(current) + np.arange(len(terminal), dtype=np.int64)
    return result


def load_cube_primitives(
    path: str | Path, primitive_indices: np.ndarray | list[int] | None = None
) -> list[CubePrimitive]:
    """Load selected records, decompressing each NPZ member exactly once."""
    names = (
        "primitive_id", "episode_id", "raw_start", "raw_end", "cube", "start_cell", "end_cell",
        "start_support", "end_support", "length_frames", "path_offsets", "path_xy", "action_offsets",
        "actions", "start_qpos", "start_qvel", "start_objects", "end_objects", "end_target_xy",
    )
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: np.asarray(z[name]) for name in names}
    n = len(arrays["primitive_id"])
    indices = np.arange(n, dtype=np.int64) if primitive_indices is None else np.asarray(primitive_indices, dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= n):
        raise ValueError("primitive_indices must be a one-dimensional array of valid primitive rows")
    rows = []
    for raw_i in indices:
        i = int(raw_i)
        ps, pe = map(int, arrays["path_offsets"][i : i + 2])
        aas, aae = map(int, arrays["action_offsets"][i : i + 2])
        rows.append(CubePrimitive(
            primitive_id=int(arrays["primitive_id"][i]), episode_id=int(arrays["episode_id"][i]),
            raw_start=int(arrays["raw_start"][i]), raw_end=int(arrays["raw_end"][i]), cube=int(arrays["cube"][i]),
            start_cell=tuple(map(int, arrays["start_cell"][i])), end_cell=tuple(map(int, arrays["end_cell"][i])),
            start_support=int(arrays["start_support"][i]), end_support=int(arrays["end_support"][i]),
            length_frames=int(arrays["length_frames"][i]), path_xy=arrays["path_xy"][ps:pe],
            actions=arrays["actions"][aas:aae], start_qpos=arrays["start_qpos"][i],
            start_qvel=arrays["start_qvel"][i], start_objects=arrays["start_objects"][i],
            end_objects=arrays["end_objects"][i], end_target_xy=arrays["end_target_xy"][i],
        ))
    return rows
