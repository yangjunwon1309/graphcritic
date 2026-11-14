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
    assert solution.costs[start] == 13.5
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
