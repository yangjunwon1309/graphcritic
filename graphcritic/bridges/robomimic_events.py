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
SETTLE_DELTA_M = 0.001
SETTLE_FRAMES = 10
CLOSE_DELTA = 1e-4
YAW_BIN_DEG = 15.0

# QC concatenates the robomimic ``object`` observation unchanged. Its 14D
# order is [eef-relative position (3), eef-relative quaternion (4), world
# position (3), world quaternion (4)]. Do not treat obs[9:16] as world pose.
OBJECT_REL_POS = slice(9, 12)
OBJECT_REL_QUAT = slice(12, 16)
OBJECT_WORLD_POS = slice(16, 19)
OBJECT_WORLD_QUAT = slice(19, 23)


def object_world_pose(observations: np.ndarray) -> np.ndarray:
    """Return object world xyz + quaternion from a QC 23D observation."""
    values = np.asarray(observations)
    if values.shape[-1] != 23:
        raise ValueError("robomimic QC observations must have width 23")
    return np.concatenate((values[..., OBJECT_WORLD_POS], values[..., OBJECT_WORLD_QUAT]), axis=-1)


def object_world_pose_from_block(object_block: np.ndarray) -> np.ndarray:
    """Return object world xyz + quaternion from a raw 14D HDF5 object block."""
    values = np.asarray(object_block)
    if values.shape[-1] != 14:
        raise ValueError("robomimic object observations must have width 14")
    return np.concatenate((values[..., 7:10], values[..., 10:14]), axis=-1)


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
    grasp_definition: str = "A"
    first_move: int | None = None
    grasp_row: int | None = None
    settling_frame: int | None = None
    pre_settle_max_displacement: float | None = None


def normalize_quaternion(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError("quaternion must have four coordinates")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("quaternion norm is zero")
    return q / norm


def rotate_vector_xyzw(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate vectors by normalized xyzw quaternions (broadcasting supported)."""
    q = normalize_quaternion(np.asarray(quat, dtype=np.float64))
    v = np.asarray(vector, dtype=np.float64)
    if q.shape[:-1] != v.shape[:-1] or q.shape[-1] != 4 or v.shape[-1] != 3:
        raise ValueError("quaternion and vector batch shapes must match")
    xyz = q[..., :3]
    w = q[..., 3:4]
    # Equivalent to q * [v, 0] * conjugate(q), with fewer temporary arrays.
    return v + 2.0 * np.cross(xyz, np.cross(xyz, v) + w * v)


def quaternion_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    qa, qb = normalize_quaternion(a), normalize_quaternion(b)
    dot = np.abs(np.sum(qa * qb, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def settling_movement_nodes(
    observations: np.ndarray,
    *,
    enabled: bool,
    window: int = WINDOW,
    position_threshold_m: float = 0.003,
    rotation_threshold_deg: float = 3.0,
    first_move_threshold_m: float = FIRST_MOVE_M,
) -> tuple[int | None, int | None, list[int]]:
    """Return settling frame, first post-settle move, and quiet chunk nodes.

    When disabled, frame zero remains excluded as in the v2.0f movement scan.
    With settling enabled, the first frame at or after one whose following
    ``window`` observed frames stay inside the supplied pose spans is the
    settle frame. Movement and candidate windows use ``window`` transitions.
    """
    values = np.asarray(observations, dtype=np.float64)
    pose = object_world_pose(values)
    position, quat = pose[:, :3], pose[:, 3:7]
    if not enabled:
        first_move = None
        for end in range(1 + window, len(values)):
            if np.linalg.norm(position[end] - position[end - window]) >= first_move_threshold_m:
                first_move = end
                break
        pre_nodes: list[int] = []
        for end in range(window, len(values), window):
            start = end - window
            if start < 1 or first_move is None or end >= first_move:
                continue
            pos_span = float(np.max(np.linalg.norm(position[start:end + 1] - position[start], axis=1)))
            rot_span = float(np.max(quaternion_angle(
                np.broadcast_to(quat[start], quat[start:end + 1].shape), quat[start:end + 1]
            )))
            if pos_span < position_threshold_m and rot_span < math.radians(rotation_threshold_deg):
                pre_nodes.append(end)
        return None, first_move, pre_nodes

    settle = None
    for start in range(1, max(1, len(values) - window + 1)):
        end = start + window - 1
        if end >= len(values):
            break
        pos_span = float(np.max(np.linalg.norm(position[start:end + 1] - position[start], axis=1)))
        rot_span = float(np.max(quaternion_angle(
            np.broadcast_to(quat[start], quat[start:end + 1].shape), quat[start:end + 1]
        )))
        if pos_span < position_threshold_m and rot_span < math.radians(rotation_threshold_deg):
            settle = start
            break
    if settle is None:
        return None, None, []

    first_move = None
    for end in range(settle + window, len(values)):
        if np.linalg.norm(position[end] - position[end - window]) >= first_move_threshold_m:
            first_move = end
            break
    pre_nodes = []
    if first_move is not None:
        first_boundary = ((settle + window - 1) // window) * window
        for end in range(max(window, first_boundary), min(first_move, len(values)), window):
            start = end - window
            if start < settle or end >= first_move:
                continue
            pos_span = float(np.max(np.linalg.norm(position[start:end + 1] - position[start], axis=1)))
            rot_span = float(np.max(quaternion_angle(
                np.broadcast_to(quat[start], quat[start:end + 1].shape), quat[start:end + 1]
            )))
            if pos_span < position_threshold_m and rot_span < math.radians(rotation_threshold_deg):
                pre_nodes.append(end)
    return settle, first_move, pre_nodes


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
    # The MH low_dim adapter stores the two mirrored finger positions.
    qpos = np.asarray(gripper_qpos, dtype=np.float64)
    if qpos.shape[-1] != 2:
        raise ValueError("robomimic gripper qpos must have two finger coordinates")
    return qpos[..., 0] - qpos[..., 1]


def _settling_frame(position: np.ndarray) -> tuple[int | None, float | None]:
    """Return the end frame of the first ten-transition <1 mm settling run."""
    pos = np.asarray(position, dtype=np.float64)
    if len(pos) <= SETTLE_FRAMES:
        return None, None
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    quiet = step < SETTLE_DELTA_M
    if len(quiet) < SETTLE_FRAMES:
        return None, None
    windows = np.convolve(quiet.astype(np.int8), np.ones(SETTLE_FRAMES, dtype=np.int8), mode="valid")
    starts = np.flatnonzero(windows == SETTLE_FRAMES)
    if not len(starts):
        return None, None
    end_frame = int(starts[0] + SETTLE_FRAMES)
    pre_settle = np.linalg.norm(pos[:end_frame + 1] - pos[0], axis=1)
    return end_frame, float(np.max(pre_settle))


def _first_object_motion(position: np.ndarray, *, after_frame: int = 0) -> int | None:
    if len(position) <= WINDOW:
        return None
    displacement = np.linalg.norm(position[WINDOW:] - position[:-WINDOW], axis=1)
    endpoints = np.arange(WINDOW, len(position))
    hits = np.flatnonzero((displacement > FIRST_MOVE_M) & (endpoints >= int(after_frame)))
    return int(hits[0] + WINDOW) if len(hits) else None


def _closing_segment_starts(opening: np.ndarray) -> np.ndarray:
    falling = np.diff(np.asarray(opening, dtype=np.float64)) < -CLOSE_DELTA
    starts = np.flatnonzero(falling & ~np.r_[False, falling[:-1]])
    return starts.astype(np.int64)


def _event_for_definition(data: RobomimicMH, demo_id: int, definition: str, *,
                          ignore_initial_settling: bool = False) -> DemoEvent:
    if definition not in {"A", "B"}:
        raise ValueError("grasp definition must be A or B")
    start, end = map(int, data.demo_offsets[demo_id:demo_id + 2])
    obs = np.asarray(data.observations[start:end], dtype=np.float64)
    reward = np.asarray(data.rewards[start:end], dtype=np.float64)
    first_success_rows = np.flatnonzero(reward > 0.0)
    first_success = int(first_success_rows[0]) if len(first_success_rows) else len(obs)
    obj_pose = object_world_pose(obs)
    position = obj_pose[:, :3]
    settling_frame, pre_settle_max = _settling_frame(position) if ignore_initial_settling else (0, None)
    first_move = None if (ignore_initial_settling and settling_frame is None) else _first_object_motion(
        position, after_frame=(int(settling_frame or 0) + WINDOW if ignore_initial_settling else 0)
    )
    opening = _opening(obs[:, 7:9])
    close_segments = _closing_segment_starts(opening)
    if definition == "A":
        close_hits = close_segments[:0] if first_move is None else close_segments[close_segments < first_move]
        grasp_row = int(close_hits[0]) if len(close_hits) else None
        close_start = grasp_row
    else:
        # The B definition combines a low opening percentile with object motion
        # and a stable object-to-effector distance across the same five frames.
        # The v2.0c predicate uses the coordinate-invariant world EEF-object
        # distance. Relative-position frame/sign are audited separately in S1.
        distance = np.linalg.norm(position - obs[:, :3], axis=1)
        opening_floor = float(np.quantile(opening, 0.20))
        grasp_row = None
        first_row = max(WINDOW, int(settling_frame or 0) + WINDOW)
        for row in range(first_row, len(obs)):
            if opening[row] <= opening_floor and first_move is not None and row >= first_move:
                if (np.linalg.norm(position[row] - position[row - WINDOW]) > FIRST_MOVE_M
                        and abs(float(distance[row] - distance[row - WINDOW])) < 0.01):
                    grasp_row = row
                    break
        prior_segments = close_segments[close_segments < grasp_row] if grasp_row is not None else np.empty(0, dtype=np.int64)
        close_start = int(prior_segments[-1]) if len(prior_segments) else (
            max(0, int(grasp_row) - 10) if grasp_row is not None else None
        )
    if grasp_row is None or close_start is None:
        return DemoEvent(demo_id, int(data.demo_skill[demo_id]), len(obs), first_success,
                         None, None, None, None, False, definition, first_move, grasp_row,
                         settling_frame, pre_settle_max)
    pre_end = close_start - WINDOW
    if pre_end < WINDOW - 1 or first_success >= len(obs) or first_success < pre_end:
        return DemoEvent(demo_id, int(data.demo_skill[demo_id]), len(obs), first_success,
                         close_start, None, None, None, False, definition, first_move, grasp_row,
                         settling_frame, pre_settle_max)
    cell = object_cell(obj_pose[grasp_row], data.task)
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
        grasp_definition=definition,
        first_move=first_move,
        grasp_row=grasp_row,
        settling_frame=settling_frame,
        pre_settle_max_displacement=pre_settle_max,
    )


def detect_demo_event(data: RobomimicMH, demo_id: int, *, definition: str = "A",
                      ignore_initial_settling: bool = False) -> DemoEvent:
    return _event_for_definition(data, demo_id, definition,
                                 ignore_initial_settling=ignore_initial_settling)


def detect_events(data: RobomimicMH, *, definition: str = "A",
                  ignore_initial_settling: bool = False) -> tuple[DemoEvent, ...]:
    return tuple(detect_demo_event(data, demo_id, definition=definition,
                                   ignore_initial_settling=ignore_initial_settling)
                 for demo_id in range(len(data.demo_names)))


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
    obj_pose = object_world_pose(values)
    pos, quat = obj_pose[:, :3], obj_pose[:, 3:7]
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
        obj_pose = object_world_pose(obs)
        obj_pos.append(obj_pose[:, :3])
        obj_quat.append(obj_pose[:, 3:7])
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
