"""Single-object demonstration graph with physical-time stationary potentials."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from graphcritic.envs.robomimic import RobomimicMH
from graphcritic.bridges.robomimic_events import (
    DemoEvent,
    WINDOW,
    cell_match,
    object_cell,
    object_world_pose,
    quaternion_angle,
    robot_frame,
    stationary_nodes,
    trailing_windows,
    physical_time_reference_rates,
    extract_pregrasp_window,
)
from graphcritic.io import save_targets
from graphcritic.types import TargetSet


LAMBDA_T = 10.5
TAU_MAX = 80.0
GAMMA_CANDIDATES = (0.99, 0.995, 0.999)


@dataclass(frozen=True)
class PrimitiveTable:
    demo_id: np.ndarray
    worker_skill: np.ndarray
    start_cell: tuple[tuple[int, ...], ...]
    pre_window: np.ndarray
    pre_last_obs: np.ndarray
    manip_frames: np.ndarray
    first_success: np.ndarray


@dataclass(frozen=True)
class SingleObjectGraph:
    task: str
    dataset_id: str
    graph_hash: str
    cost_steps: np.ndarray
    self_cost_steps: np.ndarray
    phi_steps: np.ndarray
    has_potential: np.ndarray
    is_goal: np.ndarray
    included_rows: np.ndarray
    primitive_table: PrimitiveTable
    rates: dict[str, float | int]
    metadata: dict


def heldout_better_demos(data: RobomimicMH, *, fraction: float = 0.10, seed: int = 0) -> np.ndarray:
    better = np.flatnonzero(data.demo_skill == 0)
    count = max(1, int(round(len(better) * fraction)))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(better, size=count, replace=False).astype(np.int64))


def extract_primitives(data: RobomimicMH, events: tuple[DemoEvent, ...], excluded_demos: np.ndarray) -> PrimitiveTable:
    excluded = set(np.asarray(excluded_demos, dtype=np.int64).tolist())
    demo_ids: list[int] = []
    skills: list[int] = []
    cells: list[tuple[int, ...]] = []
    windows: list[np.ndarray] = []
    last_obs: list[np.ndarray] = []
    manip: list[int] = []
    first_success: list[int] = []
    for event in events:
        if not event.detected or event.demo_id in excluded:
            continue
        lo, hi = map(int, data.demo_offsets[event.demo_id:event.demo_id + 2])
        demo_obs = data.observations[lo:hi]
        assert event.pre_end is not None and event.start_cell is not None and event.manip_frames is not None
        demo_ids.append(event.demo_id)
        skills.append(event.worker_skill)
        cells.append(event.start_cell)
        windows.append(extract_pregrasp_window(demo_obs, event))
        last_obs.append(np.asarray(demo_obs[event.pre_end], dtype=np.float32))
        manip.append(event.manip_frames)
        first_success.append(event.first_success)
    if not demo_ids:
        raise ValueError("no usable grasp primitives remain after holdout")
    return PrimitiveTable(
        demo_id=np.asarray(demo_ids, dtype=np.int32),
        worker_skill=np.asarray(skills, dtype=np.int8),
        start_cell=tuple(cells),
        pre_window=np.asarray(windows, dtype=np.float32),
        pre_last_obs=np.asarray(last_obs, dtype=np.float32),
        manip_frames=np.asarray(manip, dtype=np.float32),
        first_success=np.asarray(first_success, dtype=np.int32),
    )


def _opening(obs: np.ndarray) -> np.ndarray:
    qpos = np.asarray(obs, dtype=np.float64)[..., 7:9]
    return qpos[..., 0] - qpos[..., 1]


def _physical_tau_batch(source_obs: np.ndarray, destination_obs: np.ndarray,
                        rates: dict[str, float | int]) -> np.ndarray:
    src = np.asarray(source_obs, dtype=np.float64)
    dst = np.asarray(destination_obs, dtype=np.float64)
    pos = np.linalg.norm(src[:, :3] - dst[:, :3], axis=1) / float(rates["v_ref_m_per_frame_p75"])
    rot = quaternion_angle(src[:, 3:7], dst[:, 3:7]) / float(rates["omega_ref_rad_per_frame_p75"])
    grip = np.abs(_opening(src) - _opening(dst)) / float(rates["g_ref_opening_per_frame_p75"])
    return np.maximum.reduce((pos, rot, grip))


def physical_tau(source_obs: np.ndarray, destination_obs: np.ndarray,
                 rates: dict[str, float | int]) -> float:
    return float(_physical_tau_batch(np.asarray(source_obs)[None], np.asarray(destination_obs)[None], rates)[0])


def _primitive_key_index(primitives: PrimitiveTable) -> dict[tuple[int, ...], np.ndarray]:
    by_key: dict[tuple[int, ...], list[int]] = {}
    for index, cell in enumerate(primitives.start_cell):
        by_key.setdefault(tuple(cell), []).append(index)
    return {key: np.asarray(ids, dtype=np.int64) for key, ids in by_key.items()}


def node_potentials(
    task: str,
    obs: np.ndarray,
    stationary: np.ndarray,
    primitives: PrimitiveTable,
    rates: dict[str, float | int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return phi, selected primitive row, and selected physical-time tau."""
    values = np.asarray(obs, dtype=np.float32)
    quiet = np.asarray(stationary, dtype=np.bool_)
    phi = np.full(len(values), np.inf, dtype=np.float64)
    selected = np.full(len(values), -1, dtype=np.int32)
    selected_tau = np.full(len(values), np.nan, dtype=np.float32)
    obj = object_world_pose(values)
    robot = values[:, :9]
    primitive_by_cell = _primitive_key_index(primitives)
    node_cells = [object_cell(pose, task) for pose in obj]
    for row in np.flatnonzero(quiet):
        ids = primitive_by_cell.get(node_cells[int(row)])
        if ids is None or len(ids) == 0:
            continue
        tau = _physical_tau_batch(
            np.broadcast_to(robot[int(row)], (len(ids), robot.shape[1])),
            primitives.pre_last_obs[ids], rates,
        )
        eligible = tau <= TAU_MAX
        if not np.any(eligible):
            continue
        candidate_ids = ids[eligible]
        candidate_tau = tau[eligible]
        values_total = candidate_tau + primitives.manip_frames[candidate_ids] + LAMBDA_T
        pos = int(np.argmin(values_total))
        phi[row] = float(values_total[pos])
        selected[row] = int(candidate_ids[pos])
        selected_tau[row] = float(candidate_tau[pos])
    return phi, selected, selected_tau


def _hash_graph(arrays: dict[str, np.ndarray], config: dict) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    digest.update(b"\0")
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        digest.update(name.encode()); digest.update(b"\0")
        digest.update(arr.dtype.str.encode()); digest.update(b"\0")
        digest.update(json.dumps(list(arr.shape), separators=(",", ":")).encode()); digest.update(b"\0")
        digest.update(arr.tobytes()); digest.update(b"\0")
    return digest.hexdigest()


def build_single_object_graph(
    data: RobomimicMH,
    events: tuple[DemoEvent, ...],
    *,
    excluded_demos: np.ndarray,
    rates: dict[str, float | int] | None = None,
) -> SingleObjectGraph:
    heldout = np.zeros(len(data.demo_names), dtype=np.bool_)
    heldout[np.asarray(excluded_demos, dtype=np.int64)] = True
    rates = physical_time_reference_rates(data) if rates is None else dict(rates)
    primitives = extract_primitives(data, events, np.asarray(excluded_demos, dtype=np.int64))
    n = len(data.observations)
    phi = np.full(n, np.inf, dtype=np.float64)
    has_potential = np.zeros(n, dtype=np.bool_)
    is_goal = data.rewards > 0.0
    cost = np.full(n, np.inf, dtype=np.float64)
    self_cost = np.full(n, np.inf, dtype=np.float64)
    included_rows = ~heldout[data.source_demo]
    selected_primitive = np.full(n, -1, dtype=np.int32)
    selected_tau = np.full(n, np.nan, dtype=np.float32)
    event_by_id = {event.demo_id: event for event in events}
    for demo_id, event in event_by_id.items():
        lo, hi = map(int, data.demo_offsets[demo_id:demo_id + 2])
        obs = data.observations[lo:hi]
        stationary = stationary_nodes(obs, event)
        if not heldout[demo_id]:
            demo_phi, demo_selected, demo_tau = node_potentials(
                data.task, obs, stationary, primitives, rates,
            )
            phi[lo:hi] = demo_phi
            selected_primitive[lo:hi] = demo_selected
            selected_tau[lo:hi] = demo_tau
            has_potential[lo:hi] = np.isfinite(demo_phi)
            goals = is_goal[lo:hi]
            local = np.full(hi - lo, np.inf, dtype=np.float64)
            g0 = np.full(hi - lo, np.inf, dtype=np.float64)
            for row in range(hi - lo - 1, -1, -1):
                if goals[row]:
                    local[row] = 0.0
                    g0[row] = 0.0
                else:
                    tail = local[row + 1] + 1.0 if row + 1 < len(local) else np.inf
                    tail0 = g0[row + 1] + 1.0 if row + 1 < len(g0) else np.inf
                    local[row] = min(tail, demo_phi[row])
                    g0[row] = tail0
            cost[lo:hi] = local
            self_cost[lo:hi] = g0
        if demo_id % 16 == 0:
            pass
    config = {
        "method": "single_object_demo_chain_physical_time_v2",
        "task": data.task,
        "dataset_id": data.dataset_id,
        "window": WINDOW,
        "grid_m": 0.02,
        "yaw_bins_deg": None if data.task == "can" else 15,
        "lambda_t_frames": LAMBDA_T,
        "tau_max_frames": TAU_MAX,
        "discount_metric": "max(eef_xyz/v_ref, quat_angle/omega_ref, grip_opening/g_ref)",
        "rates": rates,
        "excluded_demo_ids": np.asarray(excluded_demos, dtype=np.int64).tolist(),
        "primitive_count": int(len(primitives.demo_id)),
    }
    graph_arrays = {
        "cost_steps": cost.astype(np.float32),
        "self_cost_steps": self_cost.astype(np.float32),
        "phi_steps": phi.astype(np.float32),
        "has_potential": has_potential,
        "is_goal": is_goal,
        "included_rows": included_rows,
        "source_demo": data.source_demo,
        "selected_primitive": selected_primitive,
        "selected_tau": selected_tau,
    }
    graph_hash = _hash_graph(graph_arrays, config)
    metadata = {"schema_version": "single-object-1", "config": config, "graph_hash": graph_hash,
                "dataset_id": data.dataset_id, "n_rows": n}
    return SingleObjectGraph(
        task=data.task, dataset_id=data.dataset_id, graph_hash=graph_hash,
        cost_steps=cost, self_cost_steps=self_cost, phi_steps=phi,
        has_potential=has_potential, is_goal=is_goal, included_rows=included_rows,
        primitive_table=primitives, rates=rates, metadata=metadata,
    )


def save_single_object_graph(graph: SingleObjectGraph, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "cost_steps": graph.cost_steps.astype(np.float32),
        "self_cost_steps": graph.self_cost_steps.astype(np.float32),
        "phi_steps": graph.phi_steps.astype(np.float32),
        "has_potential": graph.has_potential,
        "is_goal": graph.is_goal,
        "included_rows": graph.included_rows,
    }
    with target.with_suffix(".npz").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    target.with_suffix(".json").write_text(json.dumps(graph.metadata, indent=2, sort_keys=True) + "\n")


def _qc_chunk_valid(terminals: np.ndarray, h: int) -> np.ndarray:
    done = np.asarray(terminals, dtype=np.bool_)
    valid = np.zeros(len(done), dtype=np.bool_)
    starts = max(0, len(done) - h + 1)
    if not starts:
        return valid
    prefix = np.r_[0, np.cumsum(done, dtype=np.int64)]
    ids = np.arange(starts)
    valid[:starts] = (prefix[ids + h - 1] - prefix[ids]) == 0
    return valid


def make_discounted_targets(data: RobomimicMH, graph: SingleObjectGraph, gamma: float, *, h: int = WINDOW,
                            loss_mask_override: np.ndarray | None = None) -> TargetSet:
    if not 0.0 < float(gamma) < 1.0:
        raise ValueError("gamma must be in (0,1)")
    n = len(data.observations)
    valid = _qc_chunk_valid(data.terminals, h)
    loss_mask = valid.copy()
    if loss_mask_override is not None:
        override = np.asarray(loss_mask_override, dtype=np.bool_)
        if override.shape != (n,):
            raise ValueError("loss_mask_override must align with all QC dataset rows")
        loss_mask &= override
    y = np.zeros(n, dtype=np.float64)
    source = np.full(n, 3, dtype=np.uint8)
    for row in np.flatnonzero(valid):
        hi = int(row + h)
        has_success = np.flatnonzero(data.rewards[row:row + h] > 0.0)
        if len(has_success):
            elapsed = int(has_success[0]) + 1
            y[row] = (1.0 - gamma ** elapsed) / (1.0 - gamma)
            source[row] = 0
        else:
            if hi >= n or data.source_demo[hi] != data.source_demo[row] or not np.isfinite(graph.cost_steps[hi]):
                y[row] = 1.0 / (1.0 - gamma)
                source[row] = 2
            else:
                y[row] = (1.0 - gamma ** (h + graph.cost_steps[hi])) / (1.0 - gamma)
                source[row] = 1
    return TargetSet(
        y=y.astype(np.float32), valid=valid, h=h, unit="steps",
        graph_hash=graph.graph_hash, dataset_id=graph.dataset_id,
        source=source, kind="discounted", loss_mask=loss_mask,
        discount_gamma=float(gamma),
    )


def save_v20_targets(targets: TargetSet, path: str | Path, *, graph_metadata: dict) -> str:
    return save_targets(targets, path, target_provenance={
        "kind": "learned",
        "source": "v2.0 single-object MH demonstration graph",
        "graph_hash": graph_metadata["graph_hash"],
    })


def select_discount(c_start: np.ndarray) -> dict[str, float | list[float]]:
    values = np.asarray(c_start, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError("no finite C_start values for discount selection")
    median = float(np.median(finite))
    ideal = float(math.exp(-1.0 / max(median, 1e-12)))
    selected = min(GAMMA_CANDIDATES, key=lambda value: (abs(value - ideal), value))
    return {"c_start_p50": median, "gamma_ideal": ideal,
            "gamma_candidates": list(GAMMA_CANDIDATES), "gamma_selected": float(selected)}


def direct_start_cost(data: RobomimicMH, graph: SingleObjectGraph, obs: np.ndarray) -> tuple[float, bool]:
    row = np.asarray(obs, dtype=np.float32)
    cell = object_cell(object_world_pose(row), data.task)
    # A reset has no history; the initial observation is repeated to form its
    # five-frame window. Physical-time tau only uses the final observation.
    candidates = [i for i, key in enumerate(graph.primitive_table.start_cell) if tuple(key) == cell]
    if not candidates:
        return float("inf"), False
    ids = np.asarray(candidates, dtype=np.int64)
    tau = _physical_tau_batch(np.broadcast_to(row[:9], (len(ids), 9)), graph.primitive_table.pre_last_obs[ids], graph.rates)
    eligible = tau <= TAU_MAX
    if not np.any(eligible):
        return float("inf"), True
    ids = ids[eligible]
    tau = tau[eligible]
    return float(np.min(tau + graph.primitive_table.manip_frames[ids] + LAMBDA_T)), True


def graph_route_summary(graph: SingleObjectGraph, data: RobomimicMH) -> dict[str, float | int]:
    usable = graph.included_rows & np.isfinite(graph.cost_steps)
    potential_shortest = usable & graph.has_potential & (graph.phi_steps <= graph.self_cost_steps)
    data_shortest = usable & ~potential_shortest
    count = max(1, int(np.count_nonzero(usable)))
    return {
        "finite_graph_rows": int(np.count_nonzero(usable)),
        "potential_route_fraction": float(np.count_nonzero(potential_shortest) / count),
        "data_route_fraction": float(np.count_nonzero(data_shortest) / count),
        "potential_nodes": int(np.count_nonzero(graph.has_potential & graph.included_rows)),
        "goal_rows": int(np.count_nonzero(graph.is_goal & graph.included_rows)),
    }


def save_primitive_table(primitives: PrimitiveTable, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cell_width = max(len(cell) for cell in primitives.start_cell)
    cells = np.full((len(primitives.start_cell), cell_width), np.iinfo(np.int32).min, dtype=np.int32)
    for i, cell in enumerate(primitives.start_cell):
        cells[i, :len(cell)] = cell
    np.savez_compressed(
        target,
        demo_id=primitives.demo_id,
        worker_skill=primitives.worker_skill,
        start_cell=cells,
        pre_window=primitives.pre_window,
        pre_last_obs=primitives.pre_last_obs,
        manip_frames=primitives.manip_frames,
        first_success=primitives.first_success,
    )
