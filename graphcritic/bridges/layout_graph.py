"""Object-layout graph for the v1.9 cube-double decomposition.

Layouts keep cube identities. XY positions are quantized on a fixed 2 cm grid
and each cube carries a support label: table, stacked on cube 0/1, or held.
The graph is generated lazily backwards from task goal layouts so only layouts
that can reach a goal are materialized.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


GRID_M = 0.02
CLEARANCE_M = 0.06
TABLE = 0
STACKED_ON_0 = 1
STACKED_ON_1 = 2
HELD = 3
SUPPORT_NAMES = {TABLE: "table", STACKED_ON_0: "stacked_on_0", STACKED_ON_1: "stacked_on_1", HELD: "held"}


def xy_to_cell(xy: np.ndarray, grid_m: float = GRID_M) -> tuple[int, int]:
    values = np.asarray(xy, dtype=np.float64)
    if values.shape != (2,) or not np.all(np.isfinite(values)) or grid_m <= 0:
        raise ValueError("xy_to_cell expects a finite XY vector and positive grid size")
    cell = np.rint(values / float(grid_m)).astype(np.int64)
    return int(cell[0]), int(cell[1])


def cell_center(cell: tuple[int, int], grid_m: float = GRID_M) -> np.ndarray:
    return np.asarray(cell, dtype=np.float64) * float(grid_m)


def support_states(objects: np.ndarray, contact: bool = False, robot_xyz: np.ndarray | None = None) -> tuple[int, int]:
    """Classify two indexed cubes into table/stacked/held support states."""
    pose = np.asarray(objects, dtype=np.float64)
    if pose.shape != (2, 7):
        raise ValueError("objects must have shape (2,7)")
    labels = [TABLE if pose[k, 2] < 0.03 else HELD for k in range(2)]
    for k in range(2):
        j = 1 - k
        xy_gap = float(np.linalg.norm(pose[k, :2] - pose[j, :2]))
        z_gap = float(pose[k, 2] - pose[j, 2])
        if xy_gap < 0.02 and 0.03 <= z_gap <= 0.05:
            labels[k] = STACKED_ON_0 if j == 0 else STACKED_ON_1
    if contact:
        if robot_xyz is None:
            # Contact identifies an active grasp; nearest cube is selected
            # when the low-dimensional robot readout is available.
            held = 0
        else:
            robot = np.asarray(robot_xyz, dtype=np.float64)
            if robot.shape != (3,):
                raise ValueError("robot_xyz must have shape (3,)")
            held = int(np.argmin(np.linalg.norm(pose[:, :3] - robot[None, :], axis=1)))
        labels[held] = HELD
    return int(labels[0]), int(labels[1])


Layout = tuple[tuple[int, int, int], tuple[int, int, int]]


def layout_from_state(objects: np.ndarray, contact: bool = False, robot_xyz: np.ndarray | None = None) -> Layout:
    poses = np.asarray(objects, dtype=np.float64)
    supports = support_states(poses, contact=contact, robot_xyz=robot_xyz)
    return tuple((*xy_to_cell(poses[k, :2]), supports[k]) for k in range(2))  # type: ignore[return-value]


def layout_goal_set(goals_xy: np.ndarray, *, task: int, tolerance_m: float = 0.04) -> set[Layout]:
    """Create grid-center goal layouts within tolerance minus cell half-diagonal."""
    goals = np.asarray(goals_xy, dtype=np.float64)
    if goals.shape != (2, 2) or task not in range(1, 6):
        raise ValueError("goals_xy must have shape (2,2), task in 1..5")
    radius = float(tolerance_m) - GRID_M / math.sqrt(2.0)
    if radius < 0:
        raise ValueError("goal tolerance is smaller than the grid-cell half diagonal")
    choices: list[list[tuple[int, int]]] = []
    for goal in goals:
        center = xy_to_cell(goal)
        cells = []
        for ix in range(center[0] - 3, center[0] + 4):
            for iy in range(center[1] - 3, center[1] + 4):
                if np.linalg.norm(cell_center((ix, iy)) - goal) <= radius + 1e-12:
                    cells.append((ix, iy))
        choices.append(cells)
    result: set[Layout] = set()
    for c0 in choices[0]:
        for c1 in choices[1]:
            if task == 5:
                if c0 != c1:
                    continue
                support = (TABLE, STACKED_ON_0)
            else:
                support = (TABLE, TABLE)
            result.add(((c0[0], c0[1], support[0]), (c1[0], c1[1], support[1])))
    return result


def _field(record, name: str, default=None):
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _primitive_map(primitives: Iterable[object]) -> dict[tuple[int, tuple[int, int], int], list[object]]:
    result: dict[tuple[int, tuple[int, int], int], list[object]] = {}
    for primitive in primitives:
        key = (int(_field(primitive, "cube")), tuple(_field(primitive, "end_cell")), int(_field(primitive, "end_support")))
        result.setdefault(key, []).append(primitive)
    return result


def _can_apply(layout: Layout, primitive: object, *, clearance_m: float = CLEARANCE_M) -> tuple[bool, Layout]:
    k = int(_field(primitive, "cube"))
    j = 1 - k
    a = tuple(_field(primitive, "start_cell"))
    b = tuple(_field(primitive, "end_cell"))
    start_support = int(_field(primitive, "start_support"))
    end_support = int(_field(primitive, "end_support"))
    if layout[k][:2] != a or layout[k][2] != start_support:
        return False, layout
    if layout[j][2] == (STACKED_ON_0 if k == 0 else STACKED_ON_1):
        return False, layout
    other_cell = layout[j][:2]
    path_xy = np.asarray(_field(primitive, "path_xy"), dtype=np.float64)
    if path_xy.ndim != 2 or path_xy.shape[1] != 2 or len(path_xy) == 0:
        return False, layout
    # The primitive path is reused at its observed absolute XY positions.
    other_center = cell_center(other_cell)
    path_gap = np.linalg.norm(path_xy - other_center[None, :], axis=1)
    stacked_destination = end_support in (STACKED_ON_0, STACKED_ON_1)
    if stacked_destination:
        supporting_cube = 0 if end_support == STACKED_ON_0 else 1
        if supporting_cube != j or b != other_cell:
            return False, layout
        # A stack placement necessarily approaches the support cube at the
        # endpoint. Permit only a final, contiguous approach inside 6 cm.
        close = np.flatnonzero(path_gap < clearance_m)
        if len(close) and (close[0] == 0 or not np.all(np.diff(close) == 1)):
            return False, layout
        if len(close) and close[-1] != len(path_gap) - 1:
            return False, layout
        if path_gap[-1] > 0.02 + 1e-12:
            return False, layout
    elif float(np.linalg.norm(cell_center(b) - other_center)) + 1e-12 < clearance_m:
        return False, layout
    elif float(np.min(path_gap)) + 1e-12 < clearance_m:
        return False, layout
    updated = list(layout)
    updated[k] = (b[0], b[1], end_support)
    return True, tuple(updated)  # type: ignore[return-value]


@dataclass(frozen=True)
class LayoutSolution:
    states0: np.ndarray
    states1: np.ndarray
    cost_by_pair: np.ndarray
    goals: set[Layout]
    evaluated_edges: int
    primitive_count: int
    state_maps: tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], int]]

    @property
    def reachable_layout_count(self) -> int:
        return int(np.count_nonzero(np.isfinite(self.cost_by_pair)))

    def cost(self, layout: Layout) -> float:
        i = self.state_maps[0].get(tuple(layout[0]))
        j = self.state_maps[1].get(tuple(layout[1]))
        if i is None or j is None:
            return math.inf
        return float(self.cost_by_pair[i, j])


def reverse_layout_dijkstra(
    primitives: Iterable[object], goals: set[Layout], *, transplant_penalty: float = 10.5,
    clearance_m: float = CLEARANCE_M, max_nodes: int = 2_000_000,
) -> LayoutSolution:
    """Run exact reverse Dijkstra using compact product-state indexing.

    Each cube's finite state vocabulary consists of primitive endpoint
    (cell,support) pairs plus goal states. The Cartesian product is stored in
    a dense float64 table, avoiding Python dictionaries for potentially
    hundreds of thousands of reachable two-cube layouts.
    """
    if not np.isfinite(transplant_penalty) or transplant_penalty < 0:
        raise ValueError("transplant_penalty must be finite and non-negative")
    records = tuple(primitives)
    incoming = _primitive_map(records)
    state_values: list[list[tuple[int, int, int]]] = [[], []]
    for cube in (0, 1):
        found = {tuple(goal[cube]) for goal in goals}
        for primitive in records:
            if int(_field(primitive, "cube")) != cube:
                continue
            found.add((*tuple(_field(primitive, "start_cell")), int(_field(primitive, "start_support"))))
            found.add((*tuple(_field(primitive, "end_cell")), int(_field(primitive, "end_support"))))
        state_values[cube] = sorted(found)
    state_maps = [{value: i for i, value in enumerate(values)} for values in state_values]
    n0, n1 = len(state_values[0]), len(state_values[1])
    if not n0 or not n1:
        raise ValueError("layout graph needs at least one candidate state for each cube")
    n_pair = n0 * n1
    costs = np.full(n_pair, math.inf, dtype=np.float64)
    heap: list[int] = []
    heap_pos = np.full(n_pair, -1, dtype=np.int32)

    def less(left: int, right: int) -> bool:
        return costs[left] < costs[right] or (costs[left] == costs[right] and left < right)

    def swap(i: int, j: int) -> None:
        heap[i], heap[j] = heap[j], heap[i]
        heap_pos[heap[i]] = i
        heap_pos[heap[j]] = j

    def push_or_decrease(code: int) -> None:
        position = int(heap_pos[code])
        if position < 0:
            position = len(heap)
            heap.append(code)
            heap_pos[code] = position
        while position > 0:
            parent = (position - 1) // 2
            if not less(heap[position], heap[parent]):
                break
            swap(position, parent)
            position = parent

    def pop_min() -> int:
        result = heap[0]
        last = heap.pop()
        heap_pos[result] = -1
        if heap:
            heap[0] = last
            heap_pos[last] = 0
            position = 0
            while True:
                left = 2 * position + 1
                right = left + 1
                smallest = position
                if left < len(heap) and less(heap[left], heap[smallest]):
                    smallest = left
                if right < len(heap) and less(heap[right], heap[smallest]):
                    smallest = right
                if smallest == position:
                    break
                swap(position, smallest)
                position = smallest
        return result

    for goal in goals:
        i, j = state_maps[0][goal[0]], state_maps[1][goal[1]]
        code = i * n1 + j
        if costs[code] > 0.0:
            costs[code] = 0.0
            push_or_decrease(code)
    finite_count = int(np.count_nonzero(np.isfinite(costs)))
    evaluated = 0
    while heap:
        code = pop_min()
        cost = float(costs[code])
        i, j = divmod(code, n1)
        current: Layout = (state_values[0][i], state_values[1][j])
        for cube in (0, 1):
            cell = current[cube][:2]
            support = current[cube][2]
            for primitive in incoming.get((cube, cell, support), ()):
                evaluated += 1
                start_cell = tuple(_field(primitive, "start_cell"))
                start_support = int(_field(primitive, "start_support"))
                pred_state = (start_cell[0], start_cell[1], start_support)
                predecessor: Layout = ((pred_state, current[1]) if cube == 0 else (current[0], pred_state))
                allowed, destination = _can_apply(predecessor, primitive, clearance_m=clearance_m)
                if not allowed or destination != current:
                    continue
                edge_cost = float(_field(primitive, "length_frames")) + float(transplant_penalty)
                proposed = cost + edge_cost
                pi, pj = state_maps[0][predecessor[0]], state_maps[1][predecessor[1]]
                predecessor_code = pi * n1 + pj
                if proposed < costs[predecessor_code]:
                    if not np.isfinite(costs[predecessor_code]):
                        finite_count += 1
                    costs[predecessor_code] = proposed
                    push_or_decrease(predecessor_code)
                    if finite_count > max_nodes:
                        raise RuntimeError(f"layout graph exceeded max_nodes={max_nodes}")
    matrix = costs.reshape(n0, n1)
    solution = LayoutSolution(
        np.asarray(state_values[0], dtype=np.int32), np.asarray(state_values[1], dtype=np.int32),
        matrix, set(goals), evaluated, len(records), (state_maps[0], state_maps[1]),
    )
    return solution


def apply_primitive(layout: Layout, primitive: object, *, clearance_m: float = CLEARANCE_M) -> Layout | None:
    """Public transition helper, useful for replay checks and unit tests."""
    allowed, updated = _can_apply(layout, primitive, clearance_m=clearance_m)
    return updated if allowed else None
