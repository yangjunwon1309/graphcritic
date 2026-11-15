"""Event detection and object-cell encoding for robomimic MH demonstrations."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from graphcritic.envs.robomimic import RobomimicMH


WINDOW = 5
GRID_M = 0.02
STOP_POSITION_M = 0.002
STOP_ROTATION_DEG = 2.0
FIRST_MOVE_M = 0.005
CLOSE_DELTA = 1e-4
YAW_BIN_DEG = 15.0


@dataclass(frozen=True)
class DemoEvent:
    demo_id: int
    worker_skill: int
    length: int
    first_success: int
    close_start: int | None
    pre_end: int | None
    manip_frames: int | None
    start_cell: tuple[int, ...] | None
    detected: bool


def normalize_quaternion(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError("quaternion must have four coordinates")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("quaternion norm is zero")
    return q / norm


def quaternion_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    qa, qb = normalize_quaternion(a), normalize_quaternion(b)
    dot = np.abs(np.sum(qa * qb, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def quaternion_yaw(quat_xyzw: np.ndarray) -> float:
    x, y, z, w = normalize_quaternion(np.asarray(quat_xyzw, dtype=np.float64))
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def object_cell(pose: np.ndarray, task: str) -> tuple[int, ...]:
    value = np.asarray(pose, dtype=np.float64)
    if value.shape[-1] < 7:
        raise ValueError("object pose must contain xyz and xyzw quaternion")
    xy = np.rint(value[:2] / GRID_M).astype(np.int32)
    if task == "can":
        return int(xy[0]), int(xy[1])
    if task != "square":
        raise ValueError("task must be can or square")
    yaw = quaternion_yaw(value[3:7]) % (2.0 * math.pi)
    yaw_bin = int(np.rint(yaw / math.radians(YAW_BIN_DEG))) % int(360 / YAW_BIN_DEG)
    return int(xy[0]), int(xy[1]), yaw_bin


def cell_match(a: np.ndarray, b: np.ndarray, task: str, *, position_tolerance_m: float = 0.04,
               rotation_tolerance_deg: float = 15.0) -> bool:
    pa, pb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if np.linalg.norm(pa[:2] - pb[:2]) > position_tolerance_m:
        return False
    return task == "can" or float(quaternion_angle(pa[3:7], pb[3:7])) <= math.radians(rotation_tolerance_deg)


def _opening(gripper_qpos: np.ndarray) -> np.ndarray:
    # robosuite's two finger joints are mirrored and signed oppositely.
    return np.sum(np.abs(np.asarray(gripper_qpos, dtype=np.float64)), axis=-1)


def _first_object_motion(position: np.ndarray) -> int | None:
    if len(position) <= WINDOW:
        return None
    displacement = np.linalg.norm(position[WINDOW:] - position[:-WINDOW], axis=1)
    hits = np.flatnonzero(displacement > FIRST_MOVE_M)
    return int(hits[0]) if len(hits) else None


def detect_demo_event(data: RobomimicMH, demo_id: int) -> DemoEvent:
    start, end = map(int, data.demo_offsets[demo_id:demo_id + 2])
    obs = np.asarray(data.observations[start:end], dtype=np.float64)
    reward = np.asarray(data.rewards[start:end], dtype=np.float64)
    first_success_rows = np.flatnonzero(reward > 0.0)
    first_success = int(first_success_rows[0]) if len(first_success_rows) else len(obs)
    obj = obs[:, 9:23]
    position = obj[:, :3]
    move_start = _first_object_motion(position)
    if move_start is None:
        return DemoEvent(demo_id, int(data.demo_skill[demo_id]), len(obs), first_success,
                         None, None, None, None, False)
    opening = _opening(obs[:, 7:9])
    # A short median removes sensor quantization without shifting the first
    # sustained closing trend by a full control interval.
    padded = np.pad(opening, (1, 1), mode="edge")
    smoothed = np.median(np.stack((padded[:-2], padded[1:-1], padded[2:])), axis=0)
    close_hits = np.flatnonzero((np.diff(smoothed) < -CLOSE_DELTA) & (np.arange(len(obs) - 1) < move_start))
    if not len(close_hits):
        return DemoEvent(demo_id, int(data.demo_skill[demo_id]), len(obs), first_success,
                         None, None, None, None, False)
    close_start = int(close_hits[0])
    pre_end = close_start - WINDOW
    if pre_end < WINDOW - 1 or first_success < pre_end:
        return DemoEvent(demo_id, int(data.demo_skill[demo_id]), len(obs), first_success,
                         close_start, None, None, None, False)
    cell = object_cell(obj[close_start], data.task)
    return DemoEvent(
        demo_id=demo_id,
        worker_skill=int(data.demo_skill[demo_id]),
        length=len(obs),
        first_success=first_success,
        close_start=close_start,
        pre_end=pre_end,
        manip_frames=int(first_success - pre_end),
        start_cell=cell,
        detected=True,
    )


def detect_events(data: RobomimicMH) -> tuple[DemoEvent, ...]:
    return tuple(detect_demo_event(data, demo_id) for demo_id in range(len(data.demo_names)))


def robot_frame(obs: np.ndarray) -> np.ndarray:
    """Return eef position, quaternion, and gripper joint positions."""
    return np.asarray(obs, dtype=np.float32)[..., :9]


def trailing_windows(values: np.ndarray, window: int = WINDOW) -> np.ndarray:
    rows = np.asarray(values, dtype=np.float32)
    if rows.ndim != 2 or window < 1:
        raise ValueError("trailing_windows expects a matrix and positive window")
    result = np.empty((len(rows), window, rows.shape[1]), dtype=np.float32)
    for i in range(len(rows)):
        indices = np.arange(i - window + 1, i + 1)
        indices = np.maximum(indices, 0)
        result[i] = rows[indices]
    return result


def stationary_nodes(obs: np.ndarray, event: DemoEvent) -> np.ndarray:
    """Mark pre-close states with a stationary trailing five-frame window."""
    values = np.asarray(obs, dtype=np.float64)
    n = len(values)
    result = np.zeros(n, dtype=np.bool_)
    if event.close_start is None:
        return result
    obj = values[:, 9:23]
    pos, quat = obj[:, :3], obj[:, 3:7]
    opening = _opening(values[:, 7:9])
    for row in range(n):
        if row >= event.close_start:
            break
        ids = np.maximum(np.arange(row - WINDOW + 1, row + 1), 0)
        p = pos[ids]
        q = quat[ids]
        max_position = float(np.max(np.linalg.norm(p - p[0], axis=1)))
        max_angle = float(np.max(quaternion_angle(q, np.broadcast_to(q[0], q.shape))))
        closing = np.any(np.diff(opening[ids]) < -CLOSE_DELTA)
        result[row] = max_position < STOP_POSITION_M and max_angle < math.radians(STOP_ROTATION_DEG) and not closing
    return result


def extract_pregrasp_window(obs: np.ndarray, event: DemoEvent) -> np.ndarray:
    values = np.asarray(obs, dtype=np.float32)
    if not event.detected or event.pre_end is None:
        raise ValueError("cannot extract a pre-grasp window from an undetected event")
    end = int(event.pre_end)
    start = end - WINDOW + 1
    if start < 0 or end >= len(values):
        raise ValueError("pre-grasp window is outside the demonstration")
    return robot_frame(values[start:end + 1])


def physical_time_reference_rates(data: RobomimicMH) -> dict[str, float | int]:
    """P75 frame-wise eef position, rotation, and gripper rates on stationary objects."""
    eef_pos: list[np.ndarray] = []
    eef_quat: list[np.ndarray] = []
    grip: list[np.ndarray] = []
    obj_pos: list[np.ndarray] = []
    obj_quat: list[np.ndarray] = []
    for demo_id in range(len(data.demo_names)):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = np.asarray(data.observations[lo:hi], dtype=np.float64)
        eef_pos.append(obs[:, :3])
        eef_quat.append(obs[:, 3:7])
        grip.append(_opening(obs[:, 7:9]))
        obj_pos.append(obs[:, 9:12])
        obj_quat.append(obs[:, 12:16])
    rates_pos: list[np.ndarray] = []
    rates_rot: list[np.ndarray] = []
    rates_grip: list[np.ndarray] = []
    count = 0
    for p, q, g, op, oq in zip(eef_pos, eef_quat, grip, obj_pos, obj_quat, strict=True):
        if len(p) < 2:
            continue
        stationary = (np.linalg.norm(np.diff(op, axis=0), axis=1) < STOP_POSITION_M)
        stationary &= quaternion_angle(oq[1:], oq[:-1]) < math.radians(STOP_ROTATION_DEG)
        if not np.any(stationary):
            continue
        rates_pos.append(np.linalg.norm(np.diff(p, axis=0), axis=1)[stationary])
        rates_rot.append(quaternion_angle(q[1:], q[:-1])[stationary])
        rates_grip.append(np.abs(np.diff(g))[stationary])
        count += int(np.count_nonzero(stationary))
    v = np.concatenate(rates_pos)
    w = np.concatenate(rates_rot)
    g = np.concatenate(rates_grip)
    floor = 1e-8
    result = {
        "v_ref_m_per_frame_p75": max(float(np.quantile(v, 0.75)), floor),
        "omega_ref_rad_per_frame_p75": max(float(np.quantile(w, 0.75)), floor),
        "g_ref_opening_per_frame_p75": max(float(np.quantile(g, 0.75)), floor),
        "stationary_transition_count": count,
    }
    return result
