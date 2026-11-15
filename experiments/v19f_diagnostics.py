#!/usr/bin/env python3
"""No-training diagnostics for the v1.9f cube-double task-1 checkpoints.

Modes are intentionally separate so each long stage can run in its own
MemoryMax-limited process: ``evaluate`` records seeded policy rollouts,
``trajectory`` measures graph costs along successful TD episodes, and
``ranking`` compares both critics on common flow-BC candidates with TD-policy
continuations as the candidate outcome estimate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
QC_ROOT = ROOT / "third_party" / "qc"
for entry in (str(ROOT), str(QC_ROOT), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np
from scipy.stats import linregress, spearmanr

from experiments.v19_memory import RSSWatch

PHASES = {"approach": 0, "transport": 1, "other": 2}
PHASE_NAMES = {value: key for key, value in PHASES.items()}
CLASS_NAMES = (
    "success",
    "cube0_displaced_from_goal_over_4cm",
    "cube1_never_grasped_and_lifted_2cm",
    "cube1_released_over_4cm_from_goal",
    "cube1_grasped_time_limit",
    "other",
)
PENALTY_STEPS = 10.5
TOP_K = 16
MAX_DTHETA = 80.0


def _json_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def sanitize(item):
        if isinstance(item, dict):
            return {key: sanitize(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [sanitize(child) for child in item]
        if isinstance(item, np.ndarray):
            return sanitize(item.tolist())
        if isinstance(item, np.generic):
            item = item.item()
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item

    path.write_text(json.dumps(sanitize(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


def _quantiles(values, qs=(0.1, 0.5, 0.9)) -> list[float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return [float(np.quantile(array, q)) if len(array) else None for q in qs]


def _load_agent(run_dir: Path, dataset: Path):
    import jax
    import jax.numpy as jnp
    import ogbench  # noqa: F401
    from agents import agents
    from agents.acfql import get_config
    from envs.ogbench_utils import make_ogbench_env_and_datasets
    from utils.flax_utils import restore_agent_with_file

    flags = json.loads((run_dir / "flags.json").read_text())
    train_env, eval_env, train_data, _ = make_ogbench_env_and_datasets(
        flags["env_name"], dataset_path=str(dataset), compact_dataset=False
    )
    agent = _restore_agent_for_dataset(flags, run_dir, train_data)
    return flags, agent, train_env, eval_env, train_data


def _restore_agent_for_dataset(flags: dict, run_dir: Path, train_data: dict):
    import jax.numpy as jnp
    from agents import agents
    from agents.acfql import get_config
    from utils.flax_utils import restore_agent_with_file

    config = get_config()
    config.update(flags["agent"])
    config["horizon_length"] = int(flags["horizon_length"])
    agent = agents[config["agent_name"]].create(
        int(flags["seed"]), jnp.asarray(train_data["observations"][0]),
        jnp.asarray(train_data["actions"][0]), config,
    )
    return restore_agent_with_file(agent, run_dir / "params_300000.pkl")


def _live_state(env) -> tuple[np.ndarray, np.ndarray]:
    unwrapped = env.unwrapped
    return np.asarray(unwrapped._data.qpos).copy(), np.asarray(unwrapped._data.qvel).copy()


def _observation_fields(observation: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray]:
    obs = np.asarray(observation, dtype=np.float32)
    cubes = np.stack((obs[[19, 20, 21]], obs[[28, 29, 30]]), axis=0) / 10.0
    cubes += np.asarray([0.425, 0.0, 0.0], dtype=np.float32)
    effector = obs[12:15] / 10.0 + np.asarray([0.425, 0.0, 0.0], dtype=np.float32)
    return bool(obs[18] > 0.5), cubes, effector.astype(np.float32)


def _classify_episode(*, success: bool, cube0_left_goal: bool,
                      grasp_steps: list[int], release_errors: list[float],
                      timed_out: bool) -> str:
    if success:
        return CLASS_NAMES[0]
    if cube0_left_goal:
        return CLASS_NAMES[1]
    if not grasp_steps:
        return CLASS_NAMES[2]
    if any(error > 0.04 for error in release_errors):
        return CLASS_NAMES[3]
    if timed_out:
        return CLASS_NAMES[4]
    return CLASS_NAMES[5]


def evaluate(args: argparse.Namespace) -> dict:
    import jax
    import jax.numpy as jnp

    flags, agent, train_env, env, train_data = _load_agent(args.run_dir, args.dataset)
    if int(flags["horizon_length"]) != 5 or not flags["agent"]["action_chunking"]:
        raise ValueError("v1.9f evaluation expects five-step action chunks")
    action_dim = int(train_data["actions"].shape[-1])
    rng = jax.random.PRNGKey(1801)
    episodes: list[dict] = []
    observations_all: list[np.ndarray] = []
    qpos_all: list[np.ndarray] = []
    qvel_all: list[np.ndarray] = []
    phase_all: list[np.ndarray] = []
    success_all: list[np.ndarray] = []
    episode_offsets = [0]
    success_count = 0
    unwrapped = env.unwrapped

    try:
        for seed in range(args.episodes):
            args.watch.set_counts(state_count=seed, queue_size=0)
            args.watch.check()
            observation, _ = env.reset(seed=seed)
            observation = np.asarray(observation, dtype=np.float32)
            goals = np.asarray(unwrapped.cur_task_info["goal_xyzs"], dtype=np.float64)
            initial_contact, initial_cubes, _ = _observation_fields(observation)
            del initial_contact
            initial_cube1_z = float(initial_cubes[1, 2])
            action_queue: list[np.ndarray] = []
            ep_obs: list[np.ndarray] = [observation.copy()]
            qpos, qvel = _live_state(env)
            ep_qpos: list[np.ndarray] = [qpos]
            ep_qvel: list[np.ndarray] = [qvel]
            ep_phase: list[int] = [PHASES["approach"]]
            ep_success: list[bool] = [bool(getattr(unwrapped, "_success", False))]
            grasp_steps: list[int] = []
            release_errors: list[float] = []
            release_distances: list[float] = []
            ever_grasped = False
            prior_grasp_active = False
            cube0_left_goal = False
            step = 0
            success = False
            terminated = truncated = False
            while not (terminated or truncated):
                if not action_queue:
                    rng, sample_rng = jax.random.split(rng)
                    flat = np.asarray(agent.sample_actions(
                        observations=jnp.asarray(observation), rng=sample_rng
                    ), dtype=np.float32).reshape(-1, action_dim)
                    action_queue.extend(flat)
                observation, reward, terminated, truncated, _ = env.step(
                    np.clip(action_queue.pop(0), -1.0, 1.0)
                )
                observation = np.asarray(observation, dtype=np.float32)
                step += 1
                contact, cubes, _ = _observation_fields(observation)
                grasp_active = bool(contact and (cubes[1, 2] - initial_cube1_z >= 0.02))
                if grasp_active and not prior_grasp_active:
                    grasp_steps.append(step)
                if prior_grasp_active and not grasp_active:
                    release_error = float(np.linalg.norm(cubes[1] - goals[1]))
                    release_errors.append(release_error)
                    release_distances.append(release_error)
                if grasp_active:
                    ever_grasped = True
                prior_grasp_active = grasp_active
                cube0_left_goal |= bool(np.linalg.norm(cubes[0] - goals[0]) > 0.04)
                success |= bool(getattr(unwrapped, "_success", False))
                phase = (PHASES["transport"] if grasp_active else
                         PHASES["other"] if ever_grasped else PHASES["approach"])
                ep_obs.append(observation.copy())
                qpos, qvel = _live_state(env)
                ep_qpos.append(qpos)
                ep_qvel.append(qvel)
                ep_phase.append(phase)
                ep_success.append(bool(getattr(unwrapped, "_success", False)))

            timed_out = bool(truncated)
            classification = _classify_episode(
                success=success, cube0_left_goal=cube0_left_goal,
                grasp_steps=grasp_steps, release_errors=release_errors,
                timed_out=timed_out,
            )
            success_count += int(success)
            ep_obs_array = np.asarray(ep_obs, dtype=np.float32)
            ep_qpos_array = np.asarray(ep_qpos, dtype=np.float64)
            ep_qvel_array = np.asarray(ep_qvel, dtype=np.float64)
            ep_phase_array = np.asarray(ep_phase, dtype=np.uint8)
            observations_all.append(ep_obs_array)
            qpos_all.append(ep_qpos_array)
            qvel_all.append(ep_qvel_array)
            phase_all.append(ep_phase_array)
            success_all.append(np.asarray(ep_success, dtype=np.uint8))
            episode_offsets.append(episode_offsets[-1] + len(ep_obs_array))
            episodes.append({
                "seed": seed,
                "success": success,
                "success_step": step if success else None,
                "steps": step,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "classification": classification,
                "cube0_left_goal": cube0_left_goal,
                "grasp_steps": grasp_steps,
                "first_cube1_grasp_step": grasp_steps[0] if grasp_steps else None,
                "grasp_count": len(grasp_steps),
                "release_goal_distances_m": release_distances,
                "final_cube_positions_m": _observation_fields(ep_obs_array[-1])[1].tolist(),
                "goal_positions_m": goals.tolist(),
            })
            _json_write(args.out.parent / f"{args.label}-progress.json", {
                "label": args.label, "completed_episodes": len(episodes),
                "successes": success_count, "last_seed": seed,
            })
        flat_obs = np.concatenate(observations_all, axis=0)
        flat_qpos = np.concatenate(qpos_all, axis=0)
        flat_qvel = np.concatenate(qvel_all, axis=0)
        flat_phase = np.concatenate(phase_all, axis=0)
        flat_success = np.concatenate(success_all, axis=0)
        _, cubes, effector = _observation_fields(flat_obs[0])
        del cubes, effector
        all_contact = flat_obs[:, 18] > 0.5
        all_cubes = np.stack((flat_obs[:, [19, 20, 21]], flat_obs[:, [28, 29, 30]]), axis=1) / 10.0
        all_cubes += np.asarray([0.425, 0.0, 0.0], dtype=np.float32)
        all_effector = flat_obs[:, 12:15] / 10.0 + np.asarray([0.425, 0.0, 0.0], dtype=np.float32)
        np.savez_compressed(
            args.out.parent / "rollouts.npz",
            observations=flat_obs,
            qpos=flat_qpos,
            qvel=flat_qvel,
            contact=all_contact.astype(np.uint8),
            cube_positions_m=all_cubes.astype(np.float32),
            effector_positions_m=all_effector.astype(np.float32),
            phases=flat_phase,
            task_success=flat_success,
            episode_offsets=np.asarray(episode_offsets, dtype=np.int64),
            episode_seeds=np.arange(args.episodes, dtype=np.int32),
        )
    finally:
        env.close()
        train_env.close()

    counts = {name: sum(ep["classification"] == name for ep in episodes) for name in CLASS_NAMES}
    summary = {
        "label": args.label,
        "run_dir": str(args.run_dir.resolve()),
        "checkpoint": str((args.run_dir / "params_300000.pkl").resolve()),
        "episodes": args.episodes,
        "success_count": success_count,
        "success_rate": success_count / max(args.episodes, 1),
        "classification_counts": counts,
        "classification_rates": {name: count / max(args.episodes, 1) for name, count in counts.items()},
        "first_grasp_step_p10_p50_p90": _quantiles(
            [ep["first_cube1_grasp_step"] for ep in episodes if ep["first_cube1_grasp_step"] is not None]
        ),
        "grasp_count_p10_p50_p90": _quantiles([ep["grasp_count"] for ep in episodes]),
        "release_goal_distance_m_p50_p90": _quantiles(
            [value for ep in episodes for value in ep["release_goal_distances_m"]], (.5, .9)
        ),
        "episodes_detail": episodes,
        "trajectory_npz": str((args.out.parent / "rollouts.npz").resolve()),
        "eval_csv_reference": _last_eval_row(args.run_dir),
        "policy_rng": "PRNGKey(1801), split once per newly sampled 5-action chunk",
        "reset_seeds": list(range(args.episodes)),
        "grasp_definition": "obs[18]>0.5 and cube1 z at least 2 cm above its reset z",
    }
    return summary


def _last_eval_row(run_dir: Path) -> dict:
    path = run_dir / "eval.csv"
    if not path.exists():
        return {"path": str(path), "found": False}
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return {"path": str(path), "found": False}
    row = rows[-1]
    return {
        "path": str(path.resolve()),
        "step": int(float(row.get("step", 0))),
        "success": float(row.get("success", "nan")),
    }


def _load_rollout(path: Path) -> tuple[dict[str, np.ndarray], list[dict]]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    summary_path = path.parent / "evaluation.json"
    summary = json.loads(summary_path.read_text())
    return arrays, summary["episodes_detail"]


def _obs_objects(obs: np.ndarray) -> np.ndarray:
    rows = np.asarray(obs, dtype=np.float32)
    objects = np.zeros((len(rows), 2, 7), dtype=np.float64)
    objects[:, 0, :3] = rows[:, [19, 20, 21]] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    objects[:, 1, :3] = rows[:, [28, 29, 30]] / 10.0 + np.asarray([0.425, 0.0, 0.0])
    objects[:, 0, 3:] = rows[:, 22:26]
    objects[:, 1, 3:] = rows[:, 31:35]
    return objects


def _stationary_window(obs_window: np.ndarray) -> bool:
    obs = np.asarray(obs_window, dtype=np.float32)
    if len(obs) != 5 or np.any(obs[:, 18] > 0.5):
        return False
    cubes = np.stack((obs[:, [19, 20, 21]], obs[:, [28, 29, 30]]), axis=1) / 10.0
    cubes += np.asarray([0.425, 0.0, 0.0], dtype=np.float32)
    movement = np.max(np.linalg.norm(cubes - cubes[:1], axis=-1), axis=(0, 1))
    if not movement < 0.01:
        return False
    z = cubes[:, :, 2]
    xy_gap = np.linalg.norm(cubes[:, 0, :2] - cubes[:, 1, :2], axis=1)
    z01 = z[:, 0] - z[:, 1]
    z10 = -z01
    stacked0 = (xy_gap < 0.02) & (z01 >= 0.03) & (z01 <= 0.05)
    stacked1 = (xy_gap < 0.02) & (z10 >= 0.03) & (z10 <= 0.05)
    supported0 = (z[:, 0] < 0.03) | stacked0
    supported1 = (z[:, 1] < 0.03) | stacked1
    return bool(np.all(supported0 & supported1))


class GraphCost:
    """v1.9e C lookup for graph nodes and exact robot-conditioned potentials."""

    def __init__(self, dataset: Path, graph_dir: Path, layout_dir: Path,
                 primitives_path: Path, dtheta_checkpoint: Path, watch: RSSWatch):
        from graphcritic.bridges.cube_graph import load_cube_context
        from graphcritic.bridges.layout_graph import GRID_M, support_states
        from experiments.build_v19_graph import _layout_costs
        from experiments.v08_runtime import load_quasimetric_checkpoint, make_distance_predictor
        from experiments.v19e_potential import (
            _applicable, _cell_to_index, _layout_code, _packed_forbidden_masks,
            _primitive_pregrasp_windows,
        )

        self.watch = watch
        self.ctx = load_cube_context(dataset)
        graph_meta = json.loads((graph_dir / "graph.json").read_text())
        with np.load(graph_dir / "graph.npz", allow_pickle=False) as archive:
            self.graph = {key: np.asarray(archive[key]) for key in archive.files}
        self.node_ids = self.graph["node_state_ids"].astype(np.int64)
        if not np.array_equal(self.node_ids, self.ctx["graph_node_state_ids"]):
            raise ValueError("v1.9f graph node rows do not align with the cube dataset")
        self.node_cost = self.graph["cost_steps"].astype(np.float64)
        self.node_objects = self.ctx["objects"][self.node_ids]
        self.node_contact = self.ctx["states"][self.node_ids, 18] > 0.5
        self.node_robot = np.asarray(self.ctx["robot"], dtype=np.float32)
        self.node_cost_id = np.arange(len(self.node_ids), dtype=np.int64)
        self.graph_hash = graph_meta["graph_hash"]

        layout_meta = json.loads((layout_dir / "layout_graph.json").read_text())
        with np.load(layout_dir / "layout_graph.npz", allow_pickle=False) as archive:
            self.layout_state_ids = np.asarray(archive["state_indices"], dtype=np.int64)
            self.layout_cost = np.asarray(archive["C_layout"], dtype=np.float32)
        self.cells0 = np.asarray(layout_meta["cell_xy_0"], dtype=np.int32)
        self.cells1 = np.asarray(layout_meta["cell_xy_1"], dtype=np.int32)
        self.cell_maps = (_cell_to_index(self.cells0), _cell_to_index(self.cells1))
        with np.load(primitives_path, allow_pickle=False) as archive:
            names = ("cube", "start_cell", "end_cell", "start_support", "end_support", "length_frames",
                     "raw_start", "raw_end", "path_offsets", "path_xy", "release_raw_state_ids",
                     "release_boundary_raw_state_ids", "raw_state_to_graph_state")
            self.primitives = {name: np.asarray(archive[name]) for name in names}
        meta = json.loads((dtheta_checkpoint / "metadata.json").read_text())
        self.mean = np.asarray(meta["state_mean"], dtype=np.float32)
        self.std = np.asarray(meta["state_std"], dtype=np.float32)
        model, params, checkpoint_meta = load_quasimetric_checkpoint(
            dtheta_checkpoint, input_dim=95, expected_dataset_id=self.ctx["dataset_id_base"]
        )
        if checkpoint_meta.get("params_sha256") != "457edaaf0c4aed26963f130a414fd3de3862f45da0b1e2a07a7a01dd5c6f74da":
            raise ValueError("v1.9f requires the fixed d_theta r40k checkpoint")
        self.predict_distance = make_distance_predictor(model, params, batch_size=4096)
        self.pregrasp, self.t_manip, self.pregrasp_valid = _primitive_pregrasp_windows(
            self.ctx, self.primitives, self.mean, self.std
        )
        self.forbidden, self.stack_eligible = _packed_forbidden_masks(
            self.ctx["observations"], self.primitives, self.cells0, self.cells1
        )
        self.by_start: dict[tuple[int, int, int, int], list[int]] = {}
        for p in range(len(self.primitives["cube"])):
            if not self.pregrasp_valid[p]:
                continue
            key = (int(self.primitives["cube"][p]), int(self.primitives["start_cell"][p, 0]),
                   int(self.primitives["start_cell"][p, 1]), int(self.primitives["start_support"][p]))
            self.by_start.setdefault(key, []).append(p)
        self._applicable = _applicable
        self._layout_code = _layout_code
        self._layout_costs = _layout_costs
        self._support_states = support_states
        self._grid_m = GRID_M
        self.candidate_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        self._node_windows = None

    def _layout(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        objects = _obs_objects(obs[None, :])[0]
        layout = np.zeros((2, 3), dtype=np.int32)
        layout[:, :2] = np.rint(objects[:, :2] / self._grid_m).astype(np.int32)
        layout[:, 2] = self._support_states(objects, bool(obs[18] > 0.5), obs[12:15])
        return layout

    def _candidates(self, layout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        key = tuple(map(int, np.asarray(layout).reshape(-1)))
        if key in self.candidate_cache:
            return self.candidate_cache[key]
        viable_ids: list[int] = []
        viable_v: list[float] = []
        for cube in (0, 1):
            start_key = (cube, int(layout[cube, 0]), int(layout[cube, 1]), int(layout[cube, 2]))
            for primitive_id in self.by_start.get(start_key, ()):
                successor = self._applicable(
                    layout, primitive_id, self.primitives, self.cell_maps,
                    self.forbidden, self.stack_eligible,
                )
                if successor is None:
                    continue
                _, tail = self._layout_code(
                    successor, self.cells0, self.cells1, self.layout_state_ids, self.layout_cost
                )
                if np.isfinite(tail):
                    viable_ids.append(primitive_id)
                    viable_v.append(float(self.t_manip[primitive_id]) + PENALTY_STEPS + tail)
        ids_out = np.full(TOP_K, -1, dtype=np.int32)
        v_out = np.full(TOP_K, np.inf, dtype=np.float32)
        if viable_ids:
            ids = np.asarray(viable_ids, dtype=np.int32)
            values = np.asarray(viable_v, dtype=np.float64)
            take = min(TOP_K, len(ids))
            selected = np.argpartition(values, take - 1)[:take]
            selected = selected[np.argsort(values[selected], kind="stable")]
            ids_out[:take] = ids[selected]
            v_out[:take] = values[selected].astype(np.float32)
        self.candidate_cache[key] = (ids_out, v_out)
        return ids_out, v_out

    def _direct_phi(self, observation: np.ndarray, robot_window: np.ndarray) -> float:
        layout = self._layout(observation)
        ids, values = self._candidates(layout)
        valid = ids >= 0
        if np.any(valid):
            src = np.repeat(np.asarray(robot_window, dtype=np.float32)[None, :], np.count_nonzero(valid), axis=0)
            dst = self.pregrasp[ids[valid]]
            d = np.asarray(self.predict_distance(src, dst), dtype=np.float64).reshape(-1)
            keep = np.isfinite(d) & (d <= MAX_DTHETA)
            if np.any(keep):
                return float(np.min(d[keep] + values[valid][keep]))
        fallback = self._layout_costs(
            layout.reshape(1, 2, 3), self.cells0, self.cells1,
            self.layout_state_ids, self.layout_cost,
        )[0]
        return float(fallback + PENALTY_STEPS) if np.isfinite(fallback) else float("inf")

    def _ensure_node_windows(self) -> np.ndarray:
        if self._node_windows is None:
            from graphcritic.bridges.cube_graph import _robot_windows
            self._node_windows = _robot_windows(self.ctx, self.mean, self.std)[self.node_ids]
        return self._node_windows

    def _matched_node_cost(self, observation: np.ndarray, robot_window: np.ndarray) -> tuple[float, bool]:
        obs = np.asarray(observation, dtype=np.float32)
        objects = _obs_objects(obs[None, :])[0]
        d = self.node_objects[:, :, :3] - objects[None, :, :3]
        dxy = np.max(np.linalg.norm(d[:, :, :2], axis=-1), axis=1)
        dz = np.max(np.abs(d[:, :, 2]), axis=1)
        candidates = np.flatnonzero((dxy <= 0.04) & (dz <= 0.01) &
                                    (self.node_contact == bool(obs[18] > 0.5)))
        if not len(candidates):
            return float("nan"), False
        # v1.9f's trajectory rule specifies indexed XY/Z and contact matching;
        # it does not impose the graph-construction rotation threshold here.
        node_windows = self._ensure_node_windows()[candidates].astype(np.float64)
        delta = node_windows - np.asarray(robot_window, dtype=np.float64)[None, :]
        nearest = int(candidates[int(np.argmin(np.einsum("ij,ij->i", delta, delta)))])
        cost = float(self.node_cost[nearest])
        return cost, True

    def state_cost(self, obs_window: np.ndarray) -> tuple[float, str]:
        window = np.asarray(obs_window, dtype=np.float32)
        observation = window[-1]
        robot_norm = ((window[:, :19].astype(np.float64) - self.mean) / self.std).astype(np.float32)
        flat = robot_norm.reshape(95)
        if _stationary_window(window):
            value = self._direct_phi(observation, flat)
            return value, "stationary_phi" if np.isfinite(value) else "stationary_unreachable"
        value, matched = self._matched_node_cost(observation, flat)
        if not matched:
            return float("nan"), "unmatched"
        return value, "matched_node" if np.isfinite(value) else "matched_unreachable"


def trajectory(args: argparse.Namespace) -> dict:
    paths = _load_rollout(args.rollouts)
    arrays, episodes = paths
    graph_cost = GraphCost(args.dataset, args.graph_dir, args.layout_dir,
                           args.primitives, args.dtheta_checkpoint, args.watch)
    offsets = arrays["episode_offsets"]
    per_episode = []
    point_records = []
    c_values_flat: list[float] = []
    all_delta_by_phase: dict[str, list[float]] = {name: [] for name in PHASES}
    all_cost_trend: list[dict] = []
    for ep_index, episode in enumerate(episodes):
        if not episode["success"]:
            continue
        lo, hi = map(int, offsets[ep_index:ep_index + 2])
        indices = np.arange(lo, hi, 5, dtype=np.int64)
        if len(indices) == 0 or indices[-1] != hi - 1 and (hi - 1 - lo) % 5 == 0:
            indices = np.r_[indices, hi - 1]
        times = indices - lo
        costs: list[float] = []
        statuses: list[str] = []
        phases: list[str] = []
        for local_i, idx in enumerate(indices):
            wlo = max(lo, int(idx) - 4)
            window = arrays["observations"][wlo:int(idx) + 1]
            if len(window) < 5:
                window = np.concatenate((np.repeat(window[:1], 5 - len(window), axis=0), window), axis=0)
            value, status = graph_cost.state_cost(window)
            phase = PHASE_NAMES[int(arrays["phases"][idx])]
            costs.append(value)
            statuses.append(status)
            phases.append(phase)
            c_values_flat.append(value)
            point_records.append({
                "seed": int(episode["seed"]), "t": int(times[local_i]), "C_steps": value,
                "status": status, "phase": phase,
            })
            if local_i % 50 == 0:
                args.watch.set_counts(state_count=len(point_records), queue_size=0)
                args.watch.check()
        finite = np.isfinite(costs)
        rho = float(spearmanr(times[finite], np.asarray(costs)[finite]).statistic) if np.count_nonzero(finite) >= 2 else None
        slope = float(linregress(times[finite], np.asarray(costs)[finite]).slope) if np.count_nonzero(finite) >= 2 else None
        deltas = np.diff(np.asarray(costs, dtype=np.float64))
        for j, delta in enumerate(deltas):
            if np.isfinite(delta):
                all_delta_by_phase[phases[j]].append(float(delta))
        per_episode.append({
            "seed": int(episode["seed"]), "steps": int(episode["steps"]),
            "sample_count": len(times), "finite_count": int(np.count_nonzero(finite)),
            "spearman_C_vs_t": rho, "linear_slope_C_per_frame": slope,
            "positive_delta_count": int(np.count_nonzero(deltas > 0)),
            "delta_count": int(np.count_nonzero(np.isfinite(deltas))),
        })
        all_cost_trend.append({"seed": int(episode["seed"]), "times": times.tolist(), "C_steps": costs})

    statuses = [row["status"] for row in point_records]
    delta_summary = {}
    for phase, deltas in all_delta_by_phase.items():
        values = np.asarray(deltas, dtype=np.float64)
        delta_summary[phase] = {
            "n": int(len(values)),
            "mean_delta_C_per_5step_chunk": float(np.mean(values)) if len(values) else None,
            "median_delta_C_per_5step_chunk": float(np.median(values)) if len(values) else None,
            "positive_fraction": float(np.mean(values > 0)) if len(values) else None,
            "positive_mean": float(np.mean(values[values > 0])) if np.any(values > 0) else None,
        }
    rhos = [ep["spearman_C_vs_t"] for ep in per_episode if ep["spearman_C_vs_t"] is not None]
    slopes = [ep["linear_slope_C_per_frame"] for ep in per_episode if ep["linear_slope_C_per_frame"] is not None]
    result = {
        "mode": "trajectory_C_on_successful_T_rollouts",
        "rollout_file": str(args.rollouts.resolve()),
        "graph_hash": graph_cost.graph_hash,
        "successful_episodes": len(per_episode),
        "per_episode_C_and_t": all_cost_trend,
        "episode_spearman_C_vs_t_p10_p50_p90": _quantiles(rhos),
        "episode_linear_slope_C_per_frame_p10_p50_p90": _quantiles(slopes),
        "sampled_state_count": len(point_records),
        "unmatched_count": statuses.count("unmatched"),
        "unmatched_fraction": statuses.count("unmatched") / max(len(statuses), 1),
        "status_counts": {name: statuses.count(name) for name in sorted(set(statuses))},
        "delta_C_per_5step_chunk_by_phase": delta_summary,
        "positive_increase_phase": max(
            delta_summary, key=lambda name: delta_summary[name]["positive_fraction"]
            if delta_summary[name]["positive_fraction"] is not None else -1,
        ) if any(v["positive_fraction"] is not None for v in delta_summary.values()) else None,
        "points": point_records,
    }
    _json_write(args.out, result)
    return result


def _select_states(arrays: dict[str, np.ndarray], episodes: list[dict], count_per_phase: int,
                   *, failed_first: bool) -> list[dict]:
    offsets = arrays["episode_offsets"]
    selected = []
    for phase_id, phase_name in PHASE_NAMES.items():
        per_episode_candidates = []
        for ep_index, episode in enumerate(episodes):
            if not failed_first and not episode["success"]:
                continue
            if failed_first and episode["success"]:
                priority = 1
            else:
                priority = 0
            lo, hi = map(int, offsets[ep_index:ep_index + 2])
            phase_rows = np.flatnonzero(arrays["phases"][lo:hi] == phase_id)
            if not len(phase_rows):
                continue
            # One representative per contiguous phase segment: prefer the longest segment.
            splits = np.flatnonzero(np.diff(phase_rows) > 1) + 1
            segments = np.split(phase_rows, splits)
            segment = max(segments, key=len)
            local = int(segment[len(segment) // 2])
            per_episode_candidates.append((priority, int(episode["seed"]), ep_index, lo + local, len(segment)))
        per_episode_candidates.sort(key=lambda row: (row[0], row[1]))
        chosen = per_episode_candidates[:count_per_phase]
        if len(chosen) < count_per_phase:
            # Add further time points from the already represented phase segments,
            # preserving phase labels and ordering; report the actual available n.
            for priority, seed, ep_index, global_mid, seg_len in per_episode_candidates:
                if len(chosen) >= count_per_phase:
                    break
                lo, hi = map(int, offsets[ep_index:ep_index + 2])
                rows = np.flatnonzero(arrays["phases"][lo:hi] == phase_id)
                if len(rows) > 1:
                    for local in (int(rows[0]), int(rows[-1])):
                        candidate = (priority, seed, ep_index, lo + local, seg_len)
                        if all(old[3] != candidate[3] for old in chosen):
                            chosen.append(candidate)
                            if len(chosen) >= count_per_phase:
                                break
        for _, seed, ep_index, index, _ in chosen:
            lo = int(offsets[ep_index])
            selected.append({
                "source": "G" if failed_first else "T",
                "phase": phase_name,
                "seed": seed,
                "episode_index": ep_index,
                "global_index": int(index),
                "t": int(index - lo),
                "success": bool(episodes[ep_index]["success"]),
                "observation": arrays["observations"][index].copy(),
                "qpos": arrays["qpos"][index].copy(),
                "qvel": arrays["qvel"][index].copy(),
            })
    return selected


def _agent_q_values(agent, observation: np.ndarray, actions: np.ndarray):
    import jax.numpy as jnp

    obs = jnp.asarray(np.repeat(observation[None, :], len(actions), axis=0))
    q = agent.network.select("critic")(obs, actions=jnp.asarray(actions))
    return np.asarray(q, dtype=np.float64)


def _flow_candidates(agent, observation: np.ndarray, key):
    import jax
    import jax.numpy as jnp

    action_dim = int(agent.config["action_dim"])
    horizon = int(agent.config["horizon_length"])
    noises = jax.random.normal(key, (32, action_dim * horizon))
    obs = jnp.repeat(jnp.asarray(observation)[None, :], 32, axis=0)
    actions = agent.compute_flow_actions(obs, noises)
    return np.asarray(actions, dtype=np.float32)


def _critic_scores(agent_g, agent_t, observation: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import jax

    qg = _agent_q_values(agent_g, observation, candidates)
    qt = _agent_q_values(agent_t, observation, candidates)
    # Ensemble axis is first for Value; mirror AcFQLAgent._actor_q exactly.
    graph_score = -np.max(np.logaddexp(0.0, qg), axis=0)
    td_score = np.mean(qt, axis=0)  # both checkpoints configure q_agg=mean
    return graph_score, td_score


def _restore_state(env, seed: int, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    env.reset(seed=seed)
    unwrapped = env.unwrapped
    unwrapped.set_state(np.asarray(qpos), np.asarray(qvel))
    unwrapped._success = False
    return np.asarray(unwrapped.compute_observation(), dtype=np.float32)


def _rollout_candidate(env, t_agent, seed: int, qpos: np.ndarray, qvel: np.ndarray,
                       candidate: np.ndarray, rng_seed: int, repeat: int) -> int:
    import jax
    import jax.numpy as jnp

    obs = _restore_state(env, seed, qpos, qvel)
    total_steps = 0
    done = False
    success = False
    flat = np.asarray(candidate, dtype=np.float32).reshape(5, -1)
    for action in flat:
        obs, reward, terminated, truncated, _ = env.step(np.clip(action, -1.0, 1.0))
        total_steps += 1
        success |= bool(getattr(env.unwrapped, "_success", False))
        done = bool(terminated or truncated)
        if success or done:
            return total_steps if success else 400

    rng = jax.random.PRNGKey(rng_seed + repeat)
    action_dim = int(t_agent.config["action_dim"])
    action_queue: list[np.ndarray] = []
    while total_steps < 300:
        if not action_queue:
            rng, sample_rng = jax.random.split(rng)
            actions = np.asarray(t_agent.sample_actions(
                observations=jnp.asarray(obs), rng=sample_rng
            ), dtype=np.float32).reshape(-1, action_dim)
            action_queue.extend(actions)
        obs, reward, terminated, truncated, _ = env.step(
            np.clip(action_queue.pop(0), -1.0, 1.0)
        )
        total_steps += 1
        success |= bool(getattr(env.unwrapped, "_success", False))
        if success:
            return total_steps
        if terminated or truncated:
            break
    return 400


def ranking(args: argparse.Namespace) -> dict:
    import jax
    import ogbench  # noqa: F401
    import gymnasium
    from envs.ogbench_utils import make_ogbench_env_and_datasets

    g_arrays, g_episodes = _load_rollout(args.g_rollouts)
    t_arrays, t_episodes = _load_rollout(args.t_rollouts)
    g_flags = json.loads((args.g_run_dir / "flags.json").read_text())
    t_flags = json.loads((args.t_run_dir / "flags.json").read_text())
    train_env, eval_env, train_data, _ = make_ogbench_env_and_datasets(
        g_flags["env_name"], dataset_path=str(args.dataset), compact_dataset=False
    )
    g_agent = _restore_agent_for_dataset(g_flags, args.g_run_dir, train_data)
    t_agent = _restore_agent_for_dataset(t_flags, args.t_run_dir, train_data)
    del train_data
    train_env.close()
    eval_env.close()
    if g_flags["agent"]["critic_mode"] != "graph" or t_flags["agent"]["critic_mode"] != "td":
        raise ValueError("v1.9f expects the G graph and T TD checkpoints")
    selected = _select_states(g_arrays, g_episodes, 5, failed_first=True)
    selected.extend(_select_states(t_arrays, t_episodes, 5, failed_first=False))
    results_path = args.out
    results_path.parent.mkdir(parents=True, exist_ok=True)
    completed: list[dict] = []
    # The v1.9f truth environment uses the same registered task, but evaluation
    # states are restored from qpos/qvel after each reset to reinstate goal mocap.
    env = gymnasium.make("cube-double-singletask-task1-v0")
    try:
        for state_i, state in enumerate(selected):
            args.watch.set_counts(state_count=state_i, queue_size=32)
            args.watch.check()
            candidates = _flow_candidates(
                g_agent, state["observation"], jax.random.PRNGKey(7001 + state_i)
            )
            graph_score, td_score = _critic_scores(
                g_agent, t_agent, state["observation"], candidates
            )
            true_lengths = []
            for candidate_i, candidate in enumerate(candidates):
                values = [
                    _rollout_candidate(
                        env, t_agent, state["seed"], state["qpos"], state["qvel"],
                        candidate, 91001 + state_i * 101 + candidate_i * 7, repeat,
                    )
                    for repeat in range(2)
                ]
                true_lengths.append(float(np.mean(values)))
                args.watch.set_counts(state_count=state_i, queue_size=candidate_i + 1)
                if candidate_i % 4 == 0:
                    args.watch.check()
            true_lengths_array = np.asarray(true_lengths, dtype=np.float64)
            if np.std(true_lengths_array) > 1e-10:
                graph_rho = float(spearmanr(graph_score, -true_lengths_array).statistic)
                td_rho = float(spearmanr(td_score, -true_lengths_array).statistic)
            else:
                graph_rho = td_rho = None
            graph_selected = int(np.argmax(graph_score))
            td_selected = int(np.argmax(td_score))
            best = float(np.min(true_lengths_array))
            row = {
                "state_index": state_i,
                "source": state["source"],
                "phase": state["phase"],
                "seed": state["seed"],
                "t": state["t"],
                "rollout_success": state["success"],
                "graph_spearman_score_vs_minus_G_true": graph_rho,
                "td_spearman_score_vs_minus_G_true": td_rho,
                "graph_top1_regret_steps": float(true_lengths_array[graph_selected] - best),
                "td_top1_regret_steps": float(true_lengths_array[td_selected] - best),
                "G_true_std_steps": float(np.std(true_lengths_array)),
                "G_true_min_steps": best,
                "G_true_candidate_values": true_lengths,
                "graph_candidate_score_p50": float(np.median(graph_score)),
                "graph_candidate_score_gap_steps": float(np.max(-graph_score) - np.min(-graph_score)),
                "graph_selected_candidate": graph_selected,
                "td_selected_candidate": td_selected,
                "candidate_seed": 7001 + state_i,
                "td_continuation_seed_base": 91001 + state_i * 101,
                "td_repeats_per_candidate": 2,
            }
            completed.append(row)
            _json_write(results_path, {
                "mode": "policy_state_candidate_ranking",
                "completed_states": len(completed),
                "requested_states": len(selected),
                "candidate_count_per_state": 32,
                "results": completed,
            })
    finally:
        env.close()
    return _summarize_ranking(completed)


def _summarize_ranking(rows: list[dict]) -> dict:
    summary = {}
    graph_gaps = []
    for source in ("G", "T"):
        summary[source] = {}
        for phase in PHASES:
            group = [row for row in rows if row["source"] == source and row["phase"] == phase]
            graph_gaps.extend(row["graph_candidate_score_gap_steps"] for row in group)
            summary[source][phase] = {
                "n_states": len(group),
                "graph_spearman_p10_p50_p90": _quantiles([
                    row["graph_spearman_score_vs_minus_G_true"] for row in group
                    if row["graph_spearman_score_vs_minus_G_true"] is not None
                ]),
                "td_spearman_p10_p50_p90": _quantiles([
                    row["td_spearman_score_vs_minus_G_true"] for row in group
                    if row["td_spearman_score_vs_minus_G_true"] is not None
                ]),
                "graph_top1_regret_p50": _quantiles([row["graph_top1_regret_steps"] for row in group], (.5,))[0],
                "td_top1_regret_p50": _quantiles([row["td_top1_regret_steps"] for row in group], (.5,))[0],
                "G_true_signal_std_p50": _quantiles([row["G_true_std_steps"] for row in group], (.5,))[0],
                "graph_candidate_score_gap_p50_steps": _quantiles([
                    row["graph_candidate_score_gap_steps"] for row in group
                ], (.5,))[0],
            }
    return {
        "mode": "ranking_summary",
        "group_summary": summary,
        "graph_candidate_score_gap_global_p50_steps": _quantiles(graph_gaps, (.5,))[0],
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("evaluate", "trajectory", "ranking"), required=True)
    parser.add_argument("--label", choices=("G", "T"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--g-run-dir", type=Path)
    parser.add_argument("--t-run-dir", type=Path)
    parser.add_argument("--g-rollouts", type=Path)
    parser.add_argument("--t-rollouts", type=Path)
    parser.add_argument("--rollouts", type=Path)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--dataset", type=Path, default=Path("/home/url/.ogbench/data/cube-double-play-v0.npz"))
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--layout-dir", type=Path)
    parser.add_argument("--primitives", type=Path)
    parser.add_argument("--dtheta-checkpoint", type=Path)
    parser.add_argument("--memory-cap-bytes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    abort = args.out.parent / f"memory_abort_{args.mode}_{args.label or 'all'}.json"
    args.watch = RSSWatch(f"v19f-{args.mode}-{args.label or 'all'}",
                          args.memory_cap_bytes, abort, interval_s=1.0)
    with args.watch:
        args.watch.set_counts(state_count=0, queue_size=0)
        if args.mode == "evaluate":
            if not args.label or not args.run_dir:
                parser.error("evaluate requires --label and --run-dir")
            result = evaluate(args)
        elif args.mode == "trajectory":
            for name in ("rollouts", "graph_dir", "layout_dir", "primitives", "dtheta_checkpoint"):
                if getattr(args, name) is None:
                    parser.error(f"trajectory requires --{name.replace('_', '-')}")
            result = trajectory(args)
        else:
            for name in ("g_run_dir", "t_run_dir", "g_rollouts", "t_rollouts"):
                if getattr(args, name) is None:
                    parser.error(f"ranking requires --{name.replace('_', '-')}")
            result = ranking(args)
    _json_write(args.out, result)
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"episodes_detail", "points", "per_episode_C_and_t", "rows"}},
                     sort_keys=True, default=str))
    print(json.dumps({"rss_watch_max_bytes": args.watch.max_rss_bytes,
                      "memory_cap_bytes": args.memory_cap_bytes}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
