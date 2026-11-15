#!/usr/bin/env python3
"""Memory-capped v2.0d robomimic MH contract and graph diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np

from experiments.v19_memory import RSSWatch
from graphcritic.bridges.robomimic_events import WINDOW, quaternion_angle
from graphcritic.envs.robomimic import RobomimicMH, load_robomimic_mh


QC_OBS_ORDER = (
    ("robot0_eef_pos", "obs[0:3]", 3),
    ("robot0_eef_quat", "obs[3:7]", 4),
    ("robot0_gripper_qpos", "obs[7:9]", 2),
    ("object", "obs[9:23]", 14),
)
SKILLS = ("better", "okay", "worse")
SKILL_IDS = {name: index for index, name in enumerate(SKILLS)}


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_decode(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _decode(value.item())
    return value


def _env_args(value):
    decoded = _decode(value)
    return json.loads(decoded) if isinstance(decoded, str) else decoded


def _dataset_path(task: str) -> Path:
    return Path.home() / ".robomimic" / task / "mh" / "low_dim_v15.hdf5"


def _output(task: str) -> Path:
    return ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v20d"


def _demo_skill(source: h5py.File, demos: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for skill in SKILLS:
        for raw in source[f"mask/{skill}"][:]:
            name = _decode(raw)
            if name in mapping:
                raise ValueError(f"demo {name} appears in multiple skill masks")
            mapping[str(name)] = skill
    if set(mapping) != set(demos):
        raise ValueError("worker skill masks do not partition demos")
    return mapping


def stage_contract(task: str, watch: RSSWatch) -> dict:
    path = _dataset_path(task)
    output = _output(task)
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "r") as source:
        data = source["data"]
        demos = sorted(data.keys(), key=lambda name: int(name.removeprefix("demo_")))
        skill_by_demo = _demo_skill(source, demos)
        selected = []
        for skill in SKILLS:
            ids = [name for name in demos if skill_by_demo[name] == skill]
            selected.append(ids[0])

        env_args = _env_args(data.attrs.get("env_args", "{}"))
        sample_data = []
        early_jump_demo_count = 0
        early_jump_count = 0
        total_demos = 0
        for demo_name in demos:
            obs_group = data[f"{demo_name}/obs"]
            obj = np.asarray(obs_group["object"][:, :7], dtype=np.float64)
            n = len(obj)
            early = min(n, 10)
            jumps = np.linalg.norm(np.diff(obj[:early, :3], axis=0), axis=1) > 0.05
            demo_has_jump = bool(np.any(jumps))
            early_jump_demo_count += int(demo_has_jump)
            early_jump_count += int(np.count_nonzero(jumps))
            total_demos += 1

        for demo_name in selected:
            obs_group = data[f"{demo_name}/obs"]
            keys = sorted(obs_group.keys())
            shapes = {key: list(obs_group[key].shape) for key in keys}
            n = len(obs_group["robot0_eef_pos"])
            mid = sorted({int(round((n - 1) * k / 6.0)) for k in range(1, 6)})
            frames = list(range(min(10, n))) + [frame for frame in mid if frame >= 10]
            rows = []
            eef = np.asarray(obs_group["robot0_eef_pos"])
            object_pose = np.asarray(obs_group["object"][:, :7])
            for frame in frames:
                rows.append({
                    "frame": int(frame),
                    "robot0_eef_pos": np.asarray(eef[frame], dtype=np.float64).tolist(),
                    "object_0_7": np.asarray(object_pose[frame], dtype=np.float64).tolist(),
                })
            sample_data.append({
                "demo": demo_name,
                "skill": skill_by_demo[demo_name],
                "length": int(n),
                "obs_keys": keys,
                "obs_shapes": shapes,
                "sampled_frames": rows,
            })

        result = {
            "task": task,
            "dataset_path": str(path.resolve()),
            "dataset_sha256": _sha256(path),
            "demo_count": total_demos,
            "data_attrs": {str(k): _decode(v) for k, v in data.attrs.items()},
            "env_args": env_args,
            "qc_observation_concatenation": [
                {"hdf5_key": key, "qc_slice": slice_name, "dimension": dim}
                for key, slice_name, dim in QC_OBS_ORDER
            ],
            "samples": sample_data,
            "first_10_frame_jumps_over_5cm": {
                "demos_with_at_least_one_jump": early_jump_demo_count,
                "demo_fraction": early_jump_demo_count / total_demos,
                "jump_transitions": early_jump_count,
                "transitions_checked": total_demos * 9,
            },
        }
    watch.set_counts(state_count=total_demos, queue_size=0)
    target = output / "data_contract.json"
    target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _qc_alignment(data: RobomimicMH) -> dict:
    from envs.robomimic_utils import get_dataset, make_env

    env = make_env(data.env_name, seed=0)
    try:
        qc = get_dataset(env, data.env_name)
    finally:
        env.close()
    checks = {
        "observations": np.array_equal(np.asarray(qc["observations"], dtype=np.float32), data.observations),
        "next_observations": np.array_equal(np.asarray(qc["next_observations"], dtype=np.float32), data.next_observations),
        "actions": np.array_equal(np.asarray(qc["actions"], dtype=np.float32), data.actions),
        "rewards": np.array_equal(np.asarray(qc["rewards"], dtype=np.float32).reshape(-1), data.rewards),
        "terminals": np.array_equal(np.asarray(qc["terminals"], dtype=bool).reshape(-1), data.terminals),
        "masks": np.array_equal(
            np.asarray(qc["masks"], dtype=np.float32).reshape(-1),
            1.0 - data.terminals.astype(np.float32),
        ),
    }
    return {
        "row_count": int(len(data.observations)),
        "qc_row_count": int(len(qc["observations"])),
        "checks": checks,
        "passed": bool(all(checks.values())),
    }


def _demo_move_nodes(obs: np.ndarray) -> tuple[int | None, list[int]]:
    """Movement frame and stationary pre-movement chunk-boundary nodes."""
    values = np.asarray(obs, dtype=np.float64)
    position = values[:, 9:12]
    quat = values[:, 12:16]
    first_move = None
    # Movement is scanned on every five-transition window whose first frame
    # is after the ignored initial three frames. Its endpoint need not be a
    # chunk boundary.
    for end in range(3 + WINDOW, len(values)):
        start = end - WINDOW
        if np.linalg.norm(position[end] - position[start]) >= 0.005:
            first_move = end
            break

    pre_nodes: list[int] = []
    # Potential candidates are chunk-boundary nodes. Their full five-frame
    # window must begin after frame 3 and end strictly before first movement.
    for end in range(WINDOW, len(values), WINDOW):
        start = end - WINDOW
        if start < 3 or first_move is None or end >= first_move:
            continue
        pos_span = float(np.max(np.linalg.norm(position[start:end + 1] - position[start], axis=1)))
        rot_span = float(np.max(quaternion_angle(
            np.broadcast_to(quat[start], quat[start:end + 1].shape), quat[start:end + 1]
        )))
        if pos_span < 0.003 and rot_span < np.deg2rad(3.0):
            pre_nodes.append(end)
    return first_move, pre_nodes


def stage_s1(task: str, watch: RSSWatch) -> dict:
    data = load_robomimic_mh(task)
    watch.set_counts(state_count=len(data.observations), queue_size=0)
    alignment = _qc_alignment(data)
    demo_rows = []
    for demo_id, demo_name in enumerate(data.demo_names):
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = data.observations[lo:hi]
        first_move, pre_nodes = _demo_move_nodes(obs)
        success = np.flatnonzero(data.rewards[lo:hi] > 0.0)
        demo_rows.append({
            "demo_id": demo_id,
            "demo_name": demo_name,
            "skill": SKILLS[int(data.demo_skill[demo_id])],
            "length": int(hi - lo),
            "first_move_frame": first_move,
            "pre_move_node_count": int(len(pre_nodes)),
            "pre_move_node_frames": pre_nodes,
            "first_success_frame": int(success[0]) if len(success) else int(hi - lo),
            "success_detected": bool(len(success)),
        })
    detected = [row for row in demo_rows if row["first_move_frame"] is not None]
    by_skill = {}
    for skill in SKILLS:
        rows = [row for row in demo_rows if row["skill"] == skill]
        moves = [row["first_move_frame"] for row in rows if row["first_move_frame"] is not None]
        by_skill[skill] = {
            "demo_count": len(rows),
            "first_move_detected": len(moves),
            "first_move_frame_p10_p50_p90": [float(x) for x in np.quantile(moves, [0.1, 0.5, 0.9])] if moves else None,
            "pre_move_node_count_per_demo_p10_p50_p90": [
                float(x) for x in np.quantile([row["pre_move_node_count"] for row in rows], [0.1, 0.5, 0.9])
            ],
        }
    count = len(demo_rows)
    coverage = len(detected) / count if count else 0.0
    result = {
        "task": task,
        "dataset_id": data.dataset_id,
        "dataset_sha256": _sha256(data.path),
        "demo_count": count,
        "transition_alignment": alignment,
        "movement_rule": {
            "ignored_initial_frames": 3,
            "chunk_window_transitions": WINDOW,
            "position_stationary_threshold_m": 0.003,
            "orientation_stationary_threshold_deg": 3.0,
            "first_move_threshold_m": 0.005,
            "first_move_scan": "sliding five-transition windows whose first frame is at least 3",
            "pre_move_candidate_windows": "five-frame trailing windows at chunk boundaries, first frame at least 3",
        },
        "first_move_detected": len(detected),
        "first_move_detection_rate": coverage,
        "pre_move_source_candidate_excluded_demos": [row["demo_id"] for row in demo_rows if row["first_move_frame"] is None],
        "pre_move_node_count_per_demo_p10_p50_p90": [
            float(x) for x in np.quantile([row["pre_move_node_count"] for row in demo_rows], [0.1, 0.5, 0.9])
        ],
        "by_skill": by_skill,
        "demos": demo_rows,
        "gate_passed": bool(alignment["passed"] and coverage >= 0.80),
    }
    output = _output(task)
    output.mkdir(parents=True, exist_ok=True)
    (output / "s1_movement.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("contract", "s1"))
    parser.add_argument("--task", choices=("can", "square"), required=True)
    parser.add_argument("--abort-json", type=Path, required=True)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    args = parser.parse_args()
    with RSSWatch(args.stage, args.memory_cap_bytes, args.abort_json,
                  interval_s=1.0) as watch:
        result = stage_contract(args.task, watch) if args.stage == "contract" else stage_s1(args.task, watch)
    if args.stage == "s1":
        print(json.dumps({
            "task": result["task"],
            "transition_alignment": result["transition_alignment"],
            "first_move_detected": result["first_move_detected"],
            "first_move_detection_rate": result["first_move_detection_rate"],
            "pre_move_node_count_per_demo_p10_p50_p90": result["pre_move_node_count_per_demo_p10_p50_p90"],
            "by_skill": result["by_skill"],
            "gate_passed": result["gate_passed"],
            "output": str(_output(args.task) / "s1_movement.json"),
        }, indent=2, allow_nan=False))
        return 0 if result["gate_passed"] else 2
    print(json.dumps({
        "task": result["task"],
        "dataset_sha256": result["dataset_sha256"],
        "demo_count": result["demo_count"],
        "env_args": result["env_args"],
        "samples": result["samples"],
        "early_jumps": result["first_10_frame_jumps_over_5cm"],
        "output": str(_output(args.task) / "data_contract.json"),
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
