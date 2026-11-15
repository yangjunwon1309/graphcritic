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


@dataclass(frozen=True)
class CompactLayoutSolution:
    """Sparse output of the bounded-memory product-state layout search."""

    state_indices: np.ndarray
    c_layout: np.ndarray
    cell_xy_0: np.ndarray
    cell_xy_1: np.ndarray
    state_count: int
    reachable_layout_count: int
    evaluated_edges: int
    primitive_count: int
    max_queue_size: int
    goal_count: int
    forbidden_cell_counts: np.ndarray | None = None
    full_path_forbidden_cell_counts: np.ndarray | None = None


def _unique_cells(cells: np.ndarray) -> np.ndarray:
    values = np.asarray(cells, dtype=np.int32).reshape(-1, 2)
    if not len(values):
        raise ValueError("each cube needs at least one layout cell")
    return np.unique(values, axis=0).astype(np.int32, copy=False)


def _cell_ids(vocab: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Map XY integer cells to the sorted vocabulary without Python maps."""
    cells = np.asarray(vocab, dtype=np.int32)
    points = np.asarray(query, dtype=np.int32).reshape(-1, 2)
    ymin = int(np.min(cells[:, 1]))
    ymax = int(np.max(cells[:, 1]))
    xmin = int(np.min(cells[:, 0]))
    stride = ymax - ymin + 1
    keys = (cells[:, 0].astype(np.int64) - xmin) * stride + (cells[:, 1].astype(np.int64) - ymin)
    point_keys = (points[:, 0].astype(np.int64) - xmin) * stride + (points[:, 1].astype(np.int64) - ymin)
    indices = np.searchsorted(keys, point_keys)
    in_range = indices < len(keys)
    if not np.all(in_range) or not np.array_equal(keys[indices], point_keys):
        raise ValueError("layout cell is missing from the task cell vocabulary")
    return indices.astype(np.int32, copy=False)


def reverse_layout_dijkstra_compact(
    *,
    primitive_cube: np.ndarray,
    primitive_start_cell: np.ndarray,
    primitive_end_cell: np.ndarray,
    primitive_start_support: np.ndarray,
    primitive_end_support: np.ndarray,
    primitive_length_frames: np.ndarray,
    path_xy: np.ndarray,
    path_offsets: np.ndarray,
    extra_cells_0: np.ndarray,
    extra_cells_1: np.ndarray,
    goal_layouts: np.ndarray,
    effector_path_xy: np.ndarray | None = None,
    low_path_xy: np.ndarray | None = None,
    low_path_offsets: np.ndarray | None = None,
    low_effector_path_xy: np.ndarray | None = None,
    transplant_penalty: float = 10.5,
    clearance_m: float = CLEARANCE_M,
    rss_watch=None,
    destination_only_noninterference: bool = False,
) -> CompactLayoutSolution:
    """Build exact reverse costs with numeric vocabularies and an indexed heap.

    The search state is a single integer encoding ``(cell0,support0,cell1,
    support1)``. Its only cost table is one float32 vector. Incoming primitives
    use an end-cell CSR index and their non-interference sets are packed into
    bitsets before the graph walk starts; no product-state dictionaries, sets,
    tuples, or materialized edges are used by the search.
    """
    cube = np.asarray(primitive_cube, dtype=np.uint8)
    start_xy = np.asarray(primitive_start_cell, dtype=np.int32).reshape(-1, 2)
    end_xy = np.asarray(primitive_end_cell, dtype=np.int32).reshape(-1, 2)
    start_support = np.asarray(primitive_start_support, dtype=np.uint8)
    end_support = np.asarray(primitive_end_support, dtype=np.uint8)
    length = np.asarray(primitive_length_frames, dtype=np.int32)
    paths = np.asarray(path_xy, dtype=np.float32).reshape(-1, 2)
    offsets = np.asarray(path_offsets, dtype=np.int64)
    effector_paths = None if effector_path_xy is None else np.asarray(effector_path_xy, dtype=np.float32).reshape(-1, 2)
    low_paths = None if low_path_xy is None else np.asarray(low_path_xy, dtype=np.float32).reshape(-1, 2)
    low_effector_paths = (None if low_effector_path_xy is None else
                          np.asarray(low_effector_path_xy, dtype=np.float32).reshape(-1, 2))
    low_offsets = None if low_path_offsets is None else np.asarray(low_path_offsets, dtype=np.int64)
    goals = np.asarray(goal_layouts, dtype=np.int32).reshape(-1, 2, 3)
    n_primitive = len(cube)
    if not (len(start_xy) == len(end_xy) == len(start_support) == len(end_support) == len(length) == n_primitive):
        raise ValueError("primitive columns must have equal row counts")
    if offsets.shape != (n_primitive + 1,) or offsets[0] != 0 or offsets[-1] != len(paths):
        raise ValueError("primitive path offsets do not align with path_xy")
    if effector_paths is not None and len(effector_paths) != len(paths):
        raise ValueError("effector_path_xy must be frame-aligned with path_xy")
    if (low_paths is None) != (low_offsets is None):
        raise ValueError("low_path_xy and low_path_offsets must be supplied together")
    if low_paths is not None:
        if low_offsets.shape != (n_primitive + 1,) or low_offsets[0] != 0 or low_offsets[-1] != len(low_paths):
            raise ValueError("low path offsets do not align with low_path_xy")
        if low_effector_paths is not None and len(low_effector_paths) != len(low_paths):
            raise ValueError("low_effector_path_xy must align with low_path_xy")
    elif low_effector_paths is not None:
        raise ValueError("low_effector_path_xy requires low_path_xy and low_path_offsets")
    if n_primitive == 0 or np.any(cube > 1) or np.any(start_support > 3) or np.any(end_support > 3):
        raise ValueError("compact layout search requires valid non-empty primitive columns")
    if not np.isfinite(transplant_penalty) or transplant_penalty < 0 or not np.isfinite(clearance_m) or clearance_m <= 0:
        raise ValueError("penalty and clearance must be finite and non-negative/positive")
    ext0 = np.asarray(extra_cells_0, dtype=np.int32).reshape(-1, 2)
    ext1 = np.asarray(extra_cells_1, dtype=np.int32).reshape(-1, 2)
    goal_cells = goals[:, :, :2]
    # A stack destination is also a legal stationary cell for the supporting
    # cube, even if that cube never moved to the same XY in its own primitive.
    stack_cells_0 = end_xy[(cube == 1) & (end_support == STACKED_ON_0)]
    stack_cells_1 = end_xy[(cube == 0) & (end_support == STACKED_ON_1)]
    cells0 = _unique_cells(np.concatenate((start_xy[cube == 0], end_xy[cube == 0], stack_cells_0,
                                           ext0, goal_cells[:, 0]), axis=0))
    cells1 = _unique_cells(np.concatenate((start_xy[cube == 1], end_xy[cube == 1], stack_cells_1,
                                           ext1, goal_cells[:, 1]), axis=0))
    start_index = np.empty(n_primitive, dtype=np.int32)
    end_index = np.empty(n_primitive, dtype=np.int32)
    for k in (0, 1):
        selected = cube == k
        vocab = cells0 if k == 0 else cells1
        start_index[selected] = _cell_ids(vocab, start_xy[selected])
        end_index[selected] = _cell_ids(vocab, end_xy[selected])

    n0, n1 = len(cells0), len(cells1)
    state_count = n0 * 4 * n1 * 4
    if state_count <= 0 or state_count > np.iinfo(np.int32).max:
        raise ValueError(f"product state count {state_count} is outside the indexed-heap limit")
    if rss_watch is not None:
        rss_watch.set_counts(state_count=state_count, queue_size=0)

    # Numeric end-cell CSR: key=(cube * max_vocab + end_cell) * 4 + end_support.
    max_vocab = max(n0, n1)
    csr_key = (cube.astype(np.int64) * max_vocab + end_index.astype(np.int64)) * 4 + end_support
    csr_order = np.argsort(csr_key, kind="stable").astype(np.int32)
    csr_size = 2 * max_vocab * 4
    csr_counts = np.bincount(csr_key, minlength=csr_size)
    csr_offsets = np.empty(csr_size + 1, dtype=np.int64)
    csr_offsets[0] = 0
    np.cumsum(csr_counts, out=csr_offsets[1:])
    del csr_counts, csr_key

    # Precompute primitive-specific forbidden cells. The bitset is indexed by
    # the stationary cube's local cell vocabulary during the Dijkstra walk.
    from scipy.spatial import cKDTree
    centers0 = cells0.astype(np.float64) * GRID_M
    centers1 = cells1.astype(np.float64) * GRID_M
    other_trees = (cKDTree(centers1), cKDTree(centers0))
    bit_width = (max(n0, n1) + 7) // 8
    forbidden_bits = np.zeros((n_primitive, bit_width), dtype=np.uint8)
    forbidden_cell_counts = np.zeros(n_primitive, dtype=np.int32)
    full_path_forbidden_cell_counts = np.zeros(n_primitive, dtype=np.int32)
    stack_eligible = np.zeros(n_primitive, dtype=bool)
    end_cell_other = np.full(n_primitive, -1, dtype=np.int32)
    for primitive_id in range(n_primitive):
        k = int(cube[primitive_id])
        other_vocab = cells1 if k == 0 else cells0
        other_centers = centers1 if k == 0 else centers0
        first, last = int(offsets[primitive_id]), int(offsets[primitive_id + 1])
        primitive_path = paths[first:last]
        effector_path = None if effector_paths is None else effector_paths[first:last]
        if low_paths is None:
            blocking_path = primitive_path
            blocking_effector_path = effector_path
        else:
            low_first, low_last = int(low_offsets[primitive_id]), int(low_offsets[primitive_id + 1])
            blocking_path = low_paths[low_first:low_last]
            blocking_effector_path = (None if low_effector_paths is None else
                                      low_effector_paths[low_first:low_last])
        if not len(primitive_path):
            raise ValueError(f"primitive {primitive_id} has an empty path")
        def path_forbidden(cube_path, ee_path):
            result = np.zeros(len(other_vocab), dtype=bool)
            if len(cube_path):
                close_cells = other_trees[k].query_ball_point(cube_path.astype(np.float64), r=clearance_m)
                for cell_ids in close_cells:
                    if len(cell_ids):
                        result[np.asarray(cell_ids, dtype=np.int32)] = True
            if ee_path is not None and len(ee_path):
                effector_close_cells = other_trees[k].query_ball_point(ee_path.astype(np.float64), r=clearance_m)
                for cell_ids in effector_close_cells:
                    if len(cell_ids):
                        result[np.asarray(cell_ids, dtype=np.int32)] = True
            return result

        if destination_only_noninterference:
            full_forbidden = np.zeros(len(other_vocab), dtype=bool)
            forbidden = np.zeros(len(other_vocab), dtype=bool)
        else:
            full_forbidden = path_forbidden(primitive_path, effector_path)
            forbidden = path_forbidden(blocking_path, blocking_effector_path)
        destination = end_xy[primitive_id].astype(np.float64) * GRID_M
        destination_gap = np.linalg.norm(other_centers - destination[None, :], axis=1)
        forbidden |= destination_gap < clearance_m
        full_forbidden |= destination_gap < clearance_m
        forbidden_cell_counts[primitive_id] = np.count_nonzero(forbidden)
        full_path_forbidden_cell_counts[primitive_id] = np.count_nonzero(full_forbidden)
        packed = np.packbits(forbidden, bitorder="little")
        forbidden_bits[primitive_id, :len(packed)] = packed
        end_kind = int(end_support[primitive_id])
        if end_kind in (STACKED_ON_0, STACKED_ON_1):
            supporter = 0 if end_kind == STACKED_ON_0 else 1
            if supporter == 1 - k:
                if destination_only_noninterference:
                    stack_eligible[primitive_id] = True
                else:
                    path_distance = np.linalg.norm(primitive_path.astype(np.float64) - destination[None, :], axis=1)
                    near = path_distance < clearance_m
                    if effector_path is not None:
                        effector_distance = np.linalg.norm(effector_path.astype(np.float64) - destination[None, :], axis=1)
                        near |= effector_distance < clearance_m
                    near_ids = np.flatnonzero(near)
                    suffix_ok = (not len(near_ids)) or (
                        near_ids[0] > 0 and near_ids[-1] == len(path_distance) - 1
                        and np.all(np.diff(near_ids) == 1)
                    )
                    stack_eligible[primitive_id] = bool(suffix_ok and path_distance[-1] <= 0.02 + 1e-12)
                end_cell_other[primitive_id] = _cell_ids(other_vocab, end_xy[primitive_id:primitive_id + 1])[0]
    del forbidden, packed, full_forbidden

    # Encode goal states; each goal row is ((x0,y0,s0),(x1,y1,s1)).
    goal0 = _cell_ids(cells0, goals[:, 0, :2])
    goal1 = _cell_ids(cells1, goals[:, 1, :2])
    goal_codes = (((goal0.astype(np.int64) * 4 + goals[:, 0, 2]) * n1 + goal1) * 4 + goals[:, 1, 2]).astype(np.int64)

    # One float32 cost array, plus integer indexed-heap storage with no duplicate entries.
    distance = np.full(state_count, np.inf, dtype=np.float32)
    heap = np.empty(state_count, dtype=np.int64)
    heap_pos = np.full(state_count, -1, dtype=np.int32)
    heap_size = 0
    max_queue_size = 0
    evaluated = 0

    def less(left: int, right: int) -> bool:
        left_cost = distance[left]
        right_cost = distance[right]
        return bool(left_cost < right_cost or (left_cost == right_cost and left < right))

    def swap(i: int, j: int) -> None:
        left = int(heap[i]); right = int(heap[j])
        heap[i] = right; heap[j] = left
        heap_pos[right] = i; heap_pos[left] = j

    def push_or_decrease(code: int) -> None:
        nonlocal heap_size, max_queue_size
        position = int(heap_pos[code])
        if position < 0:
            position = heap_size
            heap[heap_size] = code
            heap_pos[code] = position
            heap_size += 1
            max_queue_size = max(max_queue_size, heap_size)
            if rss_watch is not None:
                rss_watch.set_counts(queue_size=heap_size)
        while position > 0:
            parent = (position - 1) // 2
            if not less(int(heap[position]), int(heap[parent])):
                break
            swap(position, parent)
            position = parent

    def pop_min() -> int:
        nonlocal heap_size
        result = int(heap[0])
        heap_size -= 1
        heap_pos[result] = -1
        if heap_size:
            last_code = int(heap[heap_size])
            heap[0] = last_code
            heap_pos[last_code] = 0
            position = 0
            while True:
                left = position * 2 + 1
                right = left + 1
                smallest = position
                if left < heap_size and less(int(heap[left]), int(heap[smallest])):
                    smallest = left
                if right < heap_size and less(int(heap[right]), int(heap[smallest])):
                    smallest = right
                if smallest == position:
                    break
                swap(position, smallest)
                position = smallest
        if rss_watch is not None:
            rss_watch.set_counts(queue_size=heap_size)
        return result

    for code in goal_codes:
        goal_code = int(code)
        if distance[goal_code] > 0.0:
            distance[goal_code] = 0.0
            push_or_decrease(goal_code)

    pop_count = 0
    penalty = np.float32(transplant_penalty)
    while heap_size:
        current_code = pop_min()
        current_cost = distance[current_code]
        q = current_code
        support1 = q & 3; q >>= 2
        cell1 = q % n1; q //= n1
        support0 = q & 3; cell0 = q >> 2
        pop_count += 1
        if rss_watch is not None and (pop_count & 1023) == 0:
            rss_watch.set_counts(state_count=state_count, queue_size=heap_size)
            rss_watch.check()
        for k in (0, 1):
            current_cell = cell0 if k == 0 else cell1
            current_support = support0 if k == 0 else support1
            key = (k * max_vocab + current_cell) * 4 + current_support
            first, last = int(csr_offsets[key]), int(csr_offsets[key + 1])
            other_cell = cell1 if k == 0 else cell0
            other_support = support1 if k == 0 else support0
            if other_support == (STACKED_ON_0 if k == 0 else STACKED_ON_1):
                continue
            for offset in range(first, last):
                primitive_id = int(csr_order[offset])
                evaluated += 1
                kind = int(end_support[primitive_id])
                if kind in (STACKED_ON_0, STACKED_ON_1):
                    supporter = 0 if kind == STACKED_ON_0 else 1
                    if supporter != 1 - k or not stack_eligible[primitive_id] or other_cell != int(end_cell_other[primitive_id]):
                        continue
                else:
                    byte = int(forbidden_bits[primitive_id, other_cell >> 3])
                    if byte & (1 << (other_cell & 7)):
                        continue
                pred_cell = int(start_index[primitive_id])
                pred_support = int(start_support[primitive_id])
                if k == 0:
                    pred_code = (((pred_cell * 4 + pred_support) * n1 + cell1) * 4 + support1)
                else:
                    pred_code = (((cell0 * 4 + support0) * n1 + pred_cell) * 4 + pred_support)
                edge_cost = np.float32(length[primitive_id]) + penalty
                proposed = np.float32(current_cost + edge_cost)
                if proposed < distance[pred_code]:
                    distance[pred_code] = proposed
                    push_or_decrease(pred_code)

    finite_count = int(np.count_nonzero(np.isfinite(distance)))
    state_indices = np.flatnonzero(np.isfinite(distance)).astype(np.int64, copy=False)
    c_layout = distance[state_indices].astype(np.float32, copy=True)
    if rss_watch is not None:
        rss_watch.set_counts(state_count=state_count, queue_size=heap_size)
        rss_watch.check()
    return CompactLayoutSolution(
        state_indices=state_indices, c_layout=c_layout,
        cell_xy_0=cells0, cell_xy_1=cells1,
        state_count=state_count, reachable_layout_count=finite_count,
        evaluated_edges=evaluated, primitive_count=n_primitive,
        max_queue_size=max_queue_size, goal_count=len(goal_codes),
        forbidden_cell_counts=forbidden_cell_counts,
        full_path_forbidden_cell_counts=full_path_forbidden_cell_counts,
    )
