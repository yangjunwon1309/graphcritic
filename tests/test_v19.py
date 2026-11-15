from types import SimpleNamespace

import numpy as np


def _primitive(*, cube=0, start=(0, 0), end=(5, 0), support_start=0, support_end=0,
               path=None, length=3):
    if path is None:
        path = np.linspace(np.asarray(start) * .02, np.asarray(end) * .02, 6)
    return SimpleNamespace(
        cube=cube, start_cell=tuple(start), end_cell=tuple(end),
        start_support=support_start, end_support=support_end,
        length_frames=length, path_xy=np.asarray(path, dtype=np.float64),
    )


def test_layout_transplant_reuses_primitive_outside_its_recorded_joint_context():
    from graphcritic.bridges.layout_graph import reverse_layout_dijkstra

    primitive = _primitive(path=np.asarray([[0.00, 0.00], [0.04, 0.00], [0.10, 0.00]]))
    goal = ((5, 0, 0), (10, 10, 0))
    start = ((0, 0, 0), (10, 10, 0))
    solution = reverse_layout_dijkstra([primitive], {goal})
    assert solution.cost(start) == 13.5
    # A coupled observed graph only contains the context in which this move
    # was recorded (cube 1 at cell (10,0)); it cannot serve the new context.
    coupled_context_edges = {(((0, 0, 0), (10, 0, 0)), ((5, 0, 0), (10, 0, 0))): 13.5}
    assert start not in {edge[0] for edge in coupled_context_edges}


def test_layout_primitive_rejects_noninterference_violation():
    from graphcritic.bridges.layout_graph import apply_primitive

    primitive = _primitive(path=np.asarray([[0.00, 0.00], [0.04, 0.00], [0.10, 0.00]]))
    too_close = ((0, 0, 0), (4, 0, 0))
    assert apply_primitive(too_close, primitive) is None


def test_layout_primitive_cannot_move_cube_with_other_cube_stacked_on_it():
    from graphcritic.bridges.layout_graph import apply_primitive, STACKED_ON_0

    primitive = _primitive(path=np.asarray([[0.00, 0.00], [0.04, 0.00], [0.10, 0.00]]))
    stacked = ((0, 0, 0), (0, 0, STACKED_ON_0))
    assert apply_primitive(stacked, primitive) is None


def test_layered_layout_potential_absent_reproduces_v18b_costs():
    from graphcritic.bridges.insert import layered_reverse_dijkstra, layered_reverse_dijkstra_with_potential

    args = (
        4, np.asarray([3]),
        np.asarray([0, 1, 2]), np.asarray([1, 2, 3]), np.asarray([1., 1., 1.]),
        np.asarray([0]), np.asarray([2]), np.asarray([2.5]),
    )
    old = layered_reverse_dijkstra(*args, b_max=2)
    new = layered_reverse_dijkstra_with_potential(*args, np.full(4, np.inf), b_max=2)
    np.testing.assert_allclose(new.cost_steps, old.cost_steps)
    np.testing.assert_array_equal(new.bridge_count, old.bridge_count)


def test_layered_layout_potential_can_shortcut_long_data_route():
    from graphcritic.bridges.insert import layered_reverse_dijkstra_with_potential

    solution = layered_reverse_dijkstra_with_potential(
        3, np.asarray([2]),
        np.asarray([0, 1]), np.asarray([1, 2]), np.asarray([100., 100.]),
        np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0),
        np.asarray([np.inf, 1., np.inf]), np.asarray([0, 2, 0], np.uint8), b_max=0,
    )
    assert solution.cost_steps[0, 0] == 101.0
    assert solution.terminal_kind[0, 0] == 2


def test_v19_discounted_targets_are_loadable_and_row_aligned(tmp_path):
    from graphcritic.io import load_targets, save_targets
    from graphcritic.types import TargetSet

    n = 12
    valid = np.asarray([True] * 8 + [False] * 4)
    source = np.where(valid, 1, 3).astype(np.uint8)
    target = TargetSet(
        y=np.where(valid, .5, 0).astype(np.float32), valid=valid, h=5, unit="steps",
        graph_hash="a" * 64, dataset_id="v19-dataset", source=source,
        kind="discounted", loss_mask=valid.copy(), discount_gamma=.995,
    )
    path = tmp_path / "targets.npz"
    save_targets(target, path, target_provenance={"kind": "learned", "spec_version": "v1.9"})
    loaded = load_targets(path, expected_dataset_id="v19-dataset", require_loss_mask=True)
    assert loaded.h == 5 and loaded.kind == "discounted"
    assert loaded.graph_hash == "a" * 64
    assert loaded.y.shape == (n,)


def test_compact_layout_uses_encoded_states_and_indexed_heap_for_multi_primitive_path():
    from graphcritic.bridges.layout_graph import reverse_layout_dijkstra_compact

    result = reverse_layout_dijkstra_compact(
        primitive_cube=np.asarray([0, 0], np.uint8),
        primitive_start_cell=np.asarray([[0, 0], [5, 0]], np.int32),
        primitive_end_cell=np.asarray([[5, 0], [10, 0]], np.int32),
        primitive_start_support=np.asarray([0, 0], np.uint8),
        primitive_end_support=np.asarray([0, 0], np.uint8),
        primitive_length_frames=np.asarray([3, 3], np.int32),
        path_xy=np.asarray([[0.00, 0], [0.04, 0], [0.10, 0],
                            [0.10, 0], [0.15, 0], [0.20, 0]], np.float32),
        path_offsets=np.asarray([0, 3, 6], np.int64),
        extra_cells_0=np.asarray([[0, 0], [5, 0], [10, 0]], np.int32),
        extra_cells_1=np.asarray([[100, 100]], np.int32),
        goal_layouts=np.asarray([[[10, 0, 0], [100, 100, 0]]], np.int32),
    )
    c0 = int(np.flatnonzero(np.all(result.cell_xy_0 == [0, 0], axis=1))[0])
    c1 = int(np.flatnonzero(np.all(result.cell_xy_1 == [100, 100], axis=1))[0])
    state = (((c0 * 4 + 0) * len(result.cell_xy_1) + c1) * 4 + 0)
    found = int(np.searchsorted(result.state_indices, state))
    assert result.state_indices[found] == state
    assert result.c_layout[found] == np.float32(27.0)
    assert result.max_queue_size <= result.state_count
    assert result.state_indices.ndim == result.c_layout.ndim == 1
    assert result.c_layout.dtype == np.float32


def test_primitive_loader_selects_rows_after_single_archive_materialization(tmp_path):
    from graphcritic.bridges.primitives import load_cube_primitives

    path = tmp_path / "primitives.npz"
    path_xy = np.arange(12, dtype=np.float32).reshape(6, 2)
    actions = np.arange(30, dtype=np.float32).reshape(6, 5)
    np.savez_compressed(
        path,
        primitive_id=np.asarray([0, 1], np.int32), episode_id=np.asarray([3, 4], np.int32),
        raw_start=np.asarray([10, 20], np.int64), raw_end=np.asarray([12, 24], np.int64),
        cube=np.asarray([0, 1], np.uint8), start_cell=np.asarray([[1, 2], [3, 4]], np.int32),
        end_cell=np.asarray([[5, 6], [7, 8]], np.int32), start_support=np.asarray([0, 1], np.uint8),
        end_support=np.asarray([0, 2], np.uint8), length_frames=np.asarray([2, 4], np.int32),
        path_offsets=np.asarray([0, 2, 6], np.int64), path_xy=path_xy,
        action_offsets=np.asarray([0, 2, 6], np.int64), actions=actions,
        start_qpos=np.zeros((2, 28), np.float32), start_qvel=np.zeros((2, 26), np.float32),
        start_objects=np.zeros((2, 2, 7), np.float32), end_objects=np.ones((2, 2, 7), np.float32),
        end_target_xy=np.asarray([[.1, .2], [.3, .4]], np.float32),
    )

    [primitive] = load_cube_primitives(path, [1])

    assert primitive.primitive_id == 1
    assert primitive.cube == 1
    np.testing.assert_array_equal(primitive.path_xy, path_xy[2:6])
    np.testing.assert_array_equal(primitive.actions, actions[2:6])


def test_compact_layout_precomputed_interference_and_stacked_support_are_respected():
    from graphcritic.bridges.layout_graph import STACKED_ON_0, reverse_layout_dijkstra_compact

    # Cube 0's route passes within 6 cm of cell (4,0), so it cannot be
    # transplanted while cube 1 occupies that cell.
    primitive = _primitive(path=np.asarray([[0.00, 0.00], [0.04, 0.00], [0.10, 0.00]]))
    result = reverse_layout_dijkstra_compact(
        primitive_cube=np.asarray([0], np.uint8),
        primitive_start_cell=np.asarray([primitive.start_cell], np.int32),
        primitive_end_cell=np.asarray([primitive.end_cell], np.int32),
        primitive_start_support=np.asarray([0], np.uint8),
        primitive_end_support=np.asarray([0], np.uint8),
        primitive_length_frames=np.asarray([3], np.int32),
        path_xy=np.asarray(primitive.path_xy, np.float32),
        path_offsets=np.asarray([0, len(primitive.path_xy)], np.int64),
        extra_cells_0=np.asarray([[0, 0], [5, 0]], np.int32),
        extra_cells_1=np.asarray([[4, 0]], np.int32),
        goal_layouts=np.asarray([[[5, 0, 0], [4, 0, 0]]], np.int32),
    )
    c0 = int(np.flatnonzero(np.all(result.cell_xy_0 == [0, 0], axis=1))[0])
    c1 = int(np.flatnonzero(np.all(result.cell_xy_1 == [4, 0], axis=1))[0])
    blocked_state = (((c0 * 4) * len(result.cell_xy_1) + c1) * 4)
    assert blocked_state not in result.state_indices

    # A destination can be stacked on the stationary cube only when its
    # support label and cell agree; this route has a valid final approach.
    stack_path = np.asarray([[0.00, 0.00], [0.04, 0.00], [0.10, 0.00]], np.float32)
    stacked = reverse_layout_dijkstra_compact(
        primitive_cube=np.asarray([1], np.uint8),
        primitive_start_cell=np.asarray([[0, 0]], np.int32),
        primitive_end_cell=np.asarray([[5, 0]], np.int32),
        primitive_start_support=np.asarray([0], np.uint8),
        primitive_end_support=np.asarray([STACKED_ON_0], np.uint8),
        primitive_length_frames=np.asarray([3], np.int32),
        path_xy=stack_path, path_offsets=np.asarray([0, 3], np.int64),
        extra_cells_0=np.asarray([[5, 0]], np.int32),
        extra_cells_1=np.asarray([[0, 0], [5, 0]], np.int32),
        goal_layouts=np.asarray([[[5, 0, 0], [5, 0, STACKED_ON_0]]], np.int32),
    )
    c0s = int(np.flatnonzero(np.all(stacked.cell_xy_0 == [5, 0], axis=1))[0])
    c1s = int(np.flatnonzero(np.all(stacked.cell_xy_1 == [0, 0], axis=1))[0])
    stacked_start = (((c0s * 4) * len(stacked.cell_xy_1) + c1s) * 4)
    assert stacked_start in stacked.state_indices


def test_compact_layout_checks_effector_path_for_noninterference():
    from graphcritic.bridges.layout_graph import reverse_layout_dijkstra_compact

    result = reverse_layout_dijkstra_compact(
        primitive_cube=np.asarray([0], np.uint8),
        primitive_start_cell=np.asarray([[0, 0]], np.int32),
        primitive_end_cell=np.asarray([[10, 0]], np.int32),
        primitive_start_support=np.asarray([0], np.uint8),
        primitive_end_support=np.asarray([0], np.uint8),
        primitive_length_frames=np.asarray([3], np.int32),
        path_xy=np.asarray([[0.00, 0.00], [0.10, 0.00]], np.float32),
        path_offsets=np.asarray([0, 2], np.int64),
        effector_path_xy=np.asarray([[0.10, 0.00], [0.10, 0.00]], np.float32),
        extra_cells_0=np.asarray([[0, 0], [10, 0]], np.int32),
        extra_cells_1=np.asarray([[5, 0]], np.int32),
        goal_layouts=np.asarray([[[10, 0, 0], [5, 0, 0]]], np.int32),
    )
    c0 = int(np.flatnonzero(np.all(result.cell_xy_0 == [0, 0], axis=1))[0])
    c1 = int(np.flatnonzero(np.all(result.cell_xy_1 == [5, 0], axis=1))[0])
    blocked_state = (((c0 * 4) * len(result.cell_xy_1) + c1) * 4)
    assert blocked_state not in result.state_indices


def test_compact_layout_requires_frame_aligned_effector_path():
    from graphcritic.bridges.layout_graph import reverse_layout_dijkstra_compact

    with np.testing.assert_raises_regex(ValueError, "frame-aligned"):
        reverse_layout_dijkstra_compact(
            primitive_cube=np.asarray([0], np.uint8),
            primitive_start_cell=np.asarray([[0, 0]], np.int32),
            primitive_end_cell=np.asarray([[5, 0]], np.int32),
            primitive_start_support=np.asarray([0], np.uint8),
            primitive_end_support=np.asarray([0], np.uint8),
            primitive_length_frames=np.asarray([3], np.int32),
            path_xy=np.asarray([[0.00, 0.00], [0.10, 0.00]], np.float32),
            path_offsets=np.asarray([0, 2], np.int64),
            effector_path_xy=np.asarray([[0.04, 0.00]], np.float32),
            extra_cells_0=np.asarray([[0, 0], [5, 0]], np.int32),
            extra_cells_1=np.asarray([[20, 20]], np.int32),
            goal_layouts=np.asarray([[[5, 0, 0], [20, 20, 0]]], np.int32),
        )


def test_puzzle_graph_artifact_hash_regression_unchanged():
    from graphcritic.config import FeatureConfig, GraphConfig
    from graphcritic.types import EdgeSet, GraphArtifact, NodeSet
    from experiments.build_judged_graph import _make_artifact

    base = GraphArtifact(
        config=GraphConfig(graph_kind="node", feature=FeatureConfig(standardize=False)),
        feature_stats={"mean": np.asarray([0.0], np.float32), "std": np.asarray([1.0], np.float32)},
        nodes=NodeSet(rep_feat=np.asarray([[0.0], [1.0], [2.0]], np.float32),
                      rep_ref=np.asarray([[-1, 0], [-1, 0], [-1, 0]], np.int64),
                      assign_cur=np.empty(0, np.int64), assign_next=np.empty(0, np.int64),
                      is_goal=np.asarray([False, False, True])),
        edges=EdgeSet(src=np.asarray([0, 1]), dst=np.asarray([1, 2]),
                      kappa=np.ones(2, np.int64), n_pos=np.ones(2, np.int64),
                      n_neg=np.zeros(2, np.int64), kind=np.zeros(2, np.int8)),
        weights=np.asarray([1.0, 1.0]), cost=np.asarray([2.0, 1.0, 0.0]),
        succ=np.asarray([1, 2, -1]),
        meta={"dataset_id": "lambda-test", "source": "test", "core_version": "0.5.0",
              "n_rows": 0, "c_max_steps": 3},
    )
    artifact = _make_artifact(
        base, np.asarray([0]), np.asarray([2]), np.asarray([2.5]), np.asarray([2.5]),
        np.asarray([3.0, 1.0, 0.0]), np.asarray([1, 2, -1]),
        judge_name="quasimetric", model_metadata={"params_sha256": "abc"},
        candidate_rule="test", window_size=5, bridge_lambda_steps=0.0,
    )
    assert artifact.content_hash == "5122c919d2bca72b4e3b8003d2cb3c782340b0256c79eb4fb76bf0219fa00012"
