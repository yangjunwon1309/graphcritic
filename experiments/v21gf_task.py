"""Task geometry for graph retrieval and world-frame inverse dynamics."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from v21gf_can2_geometry import axis_z, rot6d
from v21gf_can2_geometry import quat_to_mat as _quat_to_mat


@dataclass(frozen=True)
class Arm:
    name: str
    position: slice
    quaternion: slice
    order: str
    gripper: slice
    action: slice
    gripper_action: int


@dataclass(frozen=True)
class Object:
    name: str
    position: slice
    quaternion: slice
    rule: str
    order: str = "xyzw"


@dataclass(frozen=True)
class TaskSpec:
    arms: tuple[Arm, ...]
    objects: tuple[Object, ...]
    pairs: tuple[tuple[int, int], ...]
    horizon: int
    action_dim: int
    obs_dim: int


ARM0 = Arm("robot0", slice(0, 3), slice(3, 7), "xyzw", slice(7, 9), slice(0, 7), 6)
TRANSPORT = TaskSpec(
    (ARM0, Arm("robot1", slice(9, 12), slice(12, 16), "xyzw", slice(16, 18), slice(7, 14), 13)),
    (Object("payload", slice(18, 21), slice(21, 25), "full"),
     Object("trash", slice(25, 28), slice(28, 32), "full"),
     Object("lid_handle", slice(32, 35), slice(35, 39), "full")),
    ((0, 0), (0, 2), (1, 0), (1, 1)), 800, 14, 59,
)
CAN = TaskSpec((ARM0,), (Object("can", slice(16, 19), slice(19, 23), "tilt"),),
               ((0, 0),), 400, 7, 23)
SQUARE = TaskSpec((ARM0,), (Object("nut", slice(16, 19), slice(19, 23), "full"),),
                  ((0, 0),), 400, 7, 23)


def quat_to_mat(quat, order, *, return_bad=False):
    if order == "wxyz":
        quat = np.asarray(quat)[..., [1, 2, 3, 0]]
    elif order != "xyzw":
        raise ValueError(f"Unknown quaternion order {order}")
    return _quat_to_mat(quat, return_bad=return_bad)


def obj_rot(obj, quat):
    matrix = quat_to_mat(quat, obj.order)
    if obj.rule == "full":
        return matrix
    target = axis_z(matrix)
    cross = np.cross([0., 0., 1.], target)
    sine = np.linalg.norm(cross, axis=-1)
    angle = np.arctan2(sine, target[..., 2])
    axis = cross / np.maximum(sine[..., None], 1e-15)
    axis[(sine < 1e-15) & (target[..., 2] < 0)] = [1., 0., 0.]
    return Rotation.from_rotvec(axis * angle[..., None]).as_matrix()


def transpose(matrix):
    return matrix.swapaxes(-1, -2)


def apply(matrix, vector):
    return np.einsum("...ij,...j->...i", matrix, vector)


def raw_state(spec, observation, *, bad_counts=None):
    obs = np.asarray(observation, dtype=np.float64)
    arm_rot = [quat_to_mat(obs[..., arm.quaternion], arm.order) for arm in spec.arms]
    object_rot = [quat_to_mat(obs[..., obj.quaternion], obj.order) for obj in spec.objects]
    if bad_counts is not None:
        bad_rows = np.zeros(obs.shape[:-1], dtype=bool)
        for part in (*spec.arms, *spec.objects):
            bad = np.linalg.norm(obs[..., part.quaternion], axis=-1) < 1e-8
            bad_counts[part.name] = bad_counts.get(part.name, 0) + int(np.count_nonzero(bad))
            bad_rows |= bad
        bad_counts["any"] = bad_counts.get("any", 0) + int(np.count_nonzero(bad_rows))
    parts = []
    for arm, rot in zip(spec.arms, arm_rot):
        parts.extend((obs[..., arm.position], rot6d(rot), obs[..., arm.gripper]))
    for obj, rot in zip(spec.objects, object_rot):
        parts.extend((obs[..., obj.position], rot6d(rot) if obj.rule == "full" else axis_z(rot)))
    for a, o in spec.pairs:
        arm, obj = spec.arms[a], spec.objects[o]
        inverse = transpose(arm_rot[a])
        parts.append(apply(inverse, obs[..., obj.position] - obs[..., arm.position]))
        parts.append(rot6d(inverse @ object_rot[o]) if obj.rule == "full"
                     else apply(inverse, axis_z(object_rot[o])))
    return np.concatenate(parts, axis=-1)


def log_rotation(matrix):
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*matrix.shape[:-2], 3)


def velocity(spec, current, previous=None):
    cur = np.asarray(current, dtype=np.float64)
    if previous is None:
        return np.zeros((*cur.shape[:-1], 8 * len(spec.arms) + 6 * len(spec.objects)))
    prev = np.asarray(previous, dtype=np.float64)
    diff = cur - prev
    parts = []
    for arm in spec.arms:
        r = quat_to_mat(cur[..., arm.quaternion], arm.order)
        p = quat_to_mat(prev[..., arm.quaternion], arm.order)
        parts.extend((diff[..., arm.position], log_rotation(r @ transpose(p)), diff[..., arm.gripper]))
    for obj in spec.objects:
        r, p = (obj_rot(obj, obs[..., obj.quaternion]) for obs in (cur, prev))
        parts.extend((diff[..., obj.position], log_rotation(r @ transpose(p))))
    return np.concatenate(parts, axis=-1)


def goal(spec, current, target, closed, reference_distance=None):
    """Return a world OSC goal and its closest reference object.

    When ``reference_distance`` is supplied, arms whose closest target object is
    farther away use the target end-effector pose directly.  The default path
    retains the original Can/Square goal calculation; the final return value
    also reports the per-arm world-mode flags.
    """
    cur, tgt = np.broadcast_arrays(np.asarray(current, dtype=np.float64), np.asarray(target, dtype=np.float64))
    shape = cur.shape[:-1]
    cur, tgt = cur.reshape(-1, spec.obs_dim), tgt.reshape(-1, spec.obs_dim)
    closed = np.broadcast_to(closed, (*shape, len(spec.arms))).reshape(-1, len(spec.arms))
    goals, choices, distances, world_modes = [], [], [], []
    for a, arm in enumerate(spec.arms):
        candidates = sorted(o for i, o in spec.pairs if i == a)
        d = np.column_stack([np.linalg.norm(tgt[:, spec.objects[o].position] - tgt[:, arm.position], axis=1)
                             for o in candidates])
        choice = np.argmin(d, axis=1)
        choices.append(np.asarray(candidates)[choice])
        distance = d[np.arange(len(cur)), choice]
        distances.append(distance)
        world = (distance > float(reference_distance)) if reference_distance is not None else None
        angle = np.empty((len(cur), 3))
        position = np.empty_like(angle)
        for local, o in enumerate(candidates):
            use = choice == local
            if world is not None:
                use &= ~world
            if not np.any(use):
                continue
            obj = spec.objects[o]
            start, end = cur[use], tgt[use]
            re = quat_to_mat(start[:, arm.quaternion], arm.order)
            rw = quat_to_mat(end[:, arm.quaternion], arm.order)
            rs = obj_rot(obj, start[:, obj.quaternion])
            rt = obj_rot(obj, end[:, obj.quaternion])
            forward = rt @ transpose(rs)
            backward = transpose(forward)
            grasp = closed[use, a]
            position[use] = np.where(grasp[:, None],
                end[:, obj.position] + apply(forward, start[:, arm.position] - start[:, obj.position]),
                start[:, obj.position] + apply(backward, end[:, arm.position] - end[:, obj.position]))
            angle[use] = log_rotation(np.where(grasp[:, None, None], forward, backward @ rw @ transpose(re)))
        if world is not None:
            if np.any(world):
                re = quat_to_mat(cur[world, arm.quaternion], arm.order)
                rw = quat_to_mat(tgt[world, arm.quaternion], arm.order)
                position[world] = tgt[world, arm.position]
                angle[world] = log_rotation(rw @ transpose(re))
            world_modes.append(world)
        else:
            world_modes.append(np.zeros(len(cur), dtype=bool))
        goals.append(np.column_stack((position - cur[:, arm.position], angle, tgt[:, arm.gripper])))
    return (np.concatenate(goals, axis=1).reshape(*shape, 8 * len(spec.arms)),
            np.stack(choices, axis=1).reshape(*shape, len(spec.arms)),
            np.stack(distances, axis=1).reshape(*shape, len(spec.arms)),
            np.stack(world_modes, axis=1).reshape(*shape, len(spec.arms)))
