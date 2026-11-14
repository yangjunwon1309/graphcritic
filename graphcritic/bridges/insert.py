"""One-shot layered shortest paths for validated action-chunk bridges."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


@dataclass(frozen=True)
class LayeredPathSolution:
    """Shortest paths with an upper bound on the number of bridge edges.

    Layer ``b`` represents the number of additional bridges still available.
    ``cost_steps[b, s]`` is the exact minimum cost from state ``s`` using at
    most ``b`` bridges. Successors are flattened layer/state indices.
    """

    cost_steps: np.ndarray
    successor: np.ndarray
    bridge_count: np.ndarray
    used_bridge_mask: np.ndarray
    terminal_kind: np.ndarray | None = None


def used_bridge_mask_for_budget(
    solution: LayeredPathSolution,
    bridge_src: np.ndarray,
    bridge_dst: np.ndarray,
    *,
    n_nodes: int,
    budget: int,
) -> np.ndarray:
    """Return bridge edges used by shortest paths at exactly ``budget``.

    A path that starts with budget ``B`` can take bridges from any remaining
    budget layer in ``1..B``.  An edge is retained when it is selected as the
    successor of its source in any such layer.
    """
    n = int(n_nodes)
    b = int(budget)
    src = np.asarray(bridge_src, dtype=np.int64)
    dst = np.asarray(bridge_dst, dtype=np.int64)
    if n <= 0 or b < 0 or b >= solution.cost_steps.shape[0]:
        raise ValueError("budget must be between zero and the solved maximum")
    if src.shape != dst.shape:
        raise ValueError("bridge endpoint arrays must align")
    if solution.successor.shape[1] != n:
        raise ValueError("solution node count does not match n_nodes")
    if src.size and (np.any(src < 0) or np.any(src >= n)
                     or np.any(dst < 0) or np.any(dst >= n)):
        raise ValueError("bridge endpoint is outside the graph")
    used = np.zeros(len(src), dtype=np.bool_)
    for layer in range(1, b + 1):
        used |= solution.successor[layer, src] == ((layer - 1) * n + dst)
    return used


def layered_reverse_dijkstra(
    n_nodes: int,
    goals: np.ndarray,
    base_src: np.ndarray,
    base_dst: np.ndarray,
    base_weight: np.ndarray,
    bridge_src: np.ndarray,
    bridge_dst: np.ndarray,
    bridge_weight: np.ndarray,
    *,
    b_max: int = 2,
) -> LayeredPathSolution:
    """Run one reverse Dijkstra on the budget-layered graph.

    Data edges stay within a layer. A bridge edge goes from layer ``b`` to
    layer ``b - 1``. All goal copies are zero-cost sources, giving the exact
    shortest path under a limit of at most ``b`` bridges for each layer.
    """
    n = int(n_nodes)
    bmax = int(b_max)
    goal_ids = np.asarray(goals, dtype=np.int64)
    src = np.asarray(base_src, dtype=np.int64)
    dst = np.asarray(base_dst, dtype=np.int64)
    weight = np.asarray(base_weight, dtype=np.float64)
    bsrc = np.asarray(bridge_src, dtype=np.int64)
    bdst = np.asarray(bridge_dst, dtype=np.int64)
    bweight = np.asarray(bridge_weight, dtype=np.float64)
    if n <= 0 or bmax < 0:
        raise ValueError("n_nodes must be positive and b_max nonnegative")
    if src.shape != dst.shape or src.shape != weight.shape:
        raise ValueError("base edge arrays must align")
    if bsrc.shape != bdst.shape or bsrc.shape != bweight.shape:
        raise ValueError("bridge edge arrays must align")
    if (np.any(goal_ids < 0) or np.any(goal_ids >= n)
            or np.any(src < 0) or np.any(src >= n)
            or np.any(dst < 0) or np.any(dst >= n)
            or np.any(bsrc < 0) or np.any(bsrc >= n)
            or np.any(bdst < 0) or np.any(bdst >= n)):
        raise ValueError("node index is outside the graph")
    # Learned quasimetric bridges can have an exact zero cost (for example,
    # when two observed occurrences have identical state vectors). Temporal
    # edges remain positive, but the generic layered solver must preserve the
    # judge's bridge cost without adding an artificial epsilon.
    if np.any(~np.isfinite(weight)) or np.any(weight <= 0):
        raise ValueError("base edge weights must be finite and positive")
    if np.any(~np.isfinite(bweight)) or np.any(bweight < 0):
        raise ValueError("bridge edge weights must be finite and non-negative")

    layer_count = bmax + 1
    layer_ids = np.arange(layer_count, dtype=np.int64)
    base_src_layers = (layer_ids[:, None] * n + src[None, :]).reshape(-1)
    base_dst_layers = (layer_ids[:, None] * n + dst[None, :]).reshape(-1)
    base_weight_layers = np.broadcast_to(weight, (layer_count, len(weight))).reshape(-1)
    if bmax and len(bsrc):
        bridge_layers = np.arange(1, layer_count, dtype=np.int64)
        bridge_src_layers = (bridge_layers[:, None] * n + bsrc[None, :]).reshape(-1)
        bridge_dst_layers = ((bridge_layers[:, None] - 1) * n + bdst[None, :]).reshape(-1)
        bridge_weight_layers = np.broadcast_to(bweight, (bmax, len(bweight))).reshape(-1)
        edge_src = np.concatenate((base_src_layers, bridge_src_layers))
        edge_dst = np.concatenate((base_dst_layers, bridge_dst_layers))
        edge_weight = np.concatenate((base_weight_layers, bridge_weight_layers))
    else:
        edge_src, edge_dst, edge_weight = base_src_layers, base_dst_layers, base_weight_layers

    total_nodes = layer_count * n
    reverse = csr_matrix((edge_weight, (edge_dst, edge_src)), shape=(total_nodes, total_nodes))
    goal_layers = (layer_ids[:, None] * n + goal_ids[None, :]).reshape(-1)
    if goal_layers.size:
        costs, predecessor, _ = dijkstra(
            reverse, directed=True, indices=goal_layers, min_only=True,
            return_predecessors=True,
        )
        costs = np.asarray(costs, dtype=np.float64)
        successor = np.asarray(predecessor, dtype=np.int64)
        successor[successor < 0] = -1
    else:
        costs = np.full(total_nodes, np.inf, dtype=np.float64)
        successor = np.full(total_nodes, -1, dtype=np.int64)

    cost_layers = costs.reshape(layer_count, n)
    successor_layers = successor.reshape(layer_count, n)
    cost_layers[:, goal_ids] = 0.0
    successor_layers[:, goal_ids] = -1

    # Positive weights ensure every chosen successor has a smaller cost.
    bridge_counts_flat = np.zeros(total_nodes, dtype=np.int16)
    finite_order = np.flatnonzero(np.isfinite(costs))
    # Process equal-cost successor layers from the lower bridge budget first.
    # This handles zero-cost bridge edges, which cross from layer b to b-1
    # without decreasing the numeric distance.
    finite_order = finite_order[np.lexsort((finite_order // n, costs[finite_order]))]
    for node in finite_order:
        nxt = int(successor[node])
        if nxt >= 0:
            crosses_layer = int(node // n != nxt // n)
            bridge_counts_flat[node] = bridge_counts_flat[nxt] + crosses_layer
    bridge_counts = bridge_counts_flat.reshape(layer_count, n)

    used = np.zeros(len(bsrc), dtype=np.bool_)
    for layer in range(1, layer_count):
        used |= successor_layers[layer, bsrc] == ((layer - 1) * n + bdst)
    return LayeredPathSolution(
        cost_steps=cost_layers,
        successor=successor_layers,
        bridge_count=bridge_counts,
        used_bridge_mask=used,
    )


def layered_reverse_dijkstra_with_potential(
    n_nodes: int,
    goals: np.ndarray,
    base_src: np.ndarray,
    base_dst: np.ndarray,
    base_weight: np.ndarray,
    bridge_src: np.ndarray,
    bridge_dst: np.ndarray,
    bridge_weight: np.ndarray,
    potential: np.ndarray,
    potential_kind: np.ndarray | None = None,
    *,
    b_max: int = 2,
) -> LayeredPathSolution:
    """Layered reverse Dijkstra with per-node terminal potential costs.

    ``potential[i]`` is an optional terminal cost available at node ``i`` in
    every bridge-budget layer. Original goal nodes remain zero-cost terminals.
    ``potential_kind`` is propagated along the chosen successor path and is
    used by v1.9 to attribute data-goal versus transplanted-layout routes.
    """
    n, bmax = int(n_nodes), int(b_max)
    g = np.asarray(goals, dtype=np.int64)
    src, dst = np.asarray(base_src, dtype=np.int64), np.asarray(base_dst, dtype=np.int64)
    weight = np.asarray(base_weight, dtype=np.float64)
    bsrc, bdst = np.asarray(bridge_src, dtype=np.int64), np.asarray(bridge_dst, dtype=np.int64)
    bweight = np.asarray(bridge_weight, dtype=np.float64)
    phi = np.asarray(potential, dtype=np.float64)
    if n <= 0 or bmax < 0 or phi.shape != (n,):
        raise ValueError("invalid graph size, budget, or potential shape")
    if np.any(np.isnan(phi)) or np.any(phi < 0):
        raise ValueError("potential costs must be non-negative and not NaN")
    if (src.shape != dst.shape or src.shape != weight.shape
            or bsrc.shape != bdst.shape or bsrc.shape != bweight.shape):
        raise ValueError("edge arrays must align")
    if np.any(~np.isfinite(weight)) or np.any(weight <= 0) or np.any(~np.isfinite(bweight)) or np.any(bweight < 0):
        raise ValueError("data costs must be positive and bridge costs non-negative")
    kinds = np.zeros(n, dtype=np.uint8) if potential_kind is None else np.asarray(potential_kind, dtype=np.uint8)
    if kinds.shape != (n,):
        raise ValueError("potential_kind must align with nodes")
    if (np.any(g < 0) or np.any(g >= n) or np.any(src < 0) or np.any(src >= n)
            or np.any(dst < 0) or np.any(dst >= n) or np.any(bsrc < 0) or np.any(bsrc >= n)
            or np.any(bdst < 0) or np.any(bdst >= n)):
        raise ValueError("node index is outside the graph")

    layers = bmax + 1
    layer_ids = np.arange(layers, dtype=np.int64)
    bsrc_layers = (layer_ids[:, None] * n + src[None, :]).reshape(-1)
    bdst_layers = (layer_ids[:, None] * n + dst[None, :]).reshape(-1)
    bw_layers = np.broadcast_to(weight, (layers, len(weight))).reshape(-1)
    if bmax and len(bsrc):
        bridge_layers = np.arange(1, layers, dtype=np.int64)
        esrc = np.concatenate((bsrc_layers, (bridge_layers[:, None] * n + bsrc[None, :]).reshape(-1)))
        edst = np.concatenate((bdst_layers, (((bridge_layers[:, None] - 1) * n + bdst[None, :])).reshape(-1)))
        ew = np.concatenate((bw_layers, np.broadcast_to(bweight, (bmax, len(bweight))).reshape(-1)))
    else:
        esrc, edst, ew = bsrc_layers, bdst_layers, bw_layers
    total = layers * n
    super_node = total
    finite_phi = np.flatnonzero(np.isfinite(phi) & (phi > 0))
    potential_src = np.tile(finite_phi, layers) + np.repeat(np.arange(layers, dtype=np.int64) * n, len(finite_phi))
    potential_dst = np.full(len(potential_src), super_node, dtype=np.int64)
    potential_weight = np.tile(phi[finite_phi], layers)
    reverse = csr_matrix(
        (np.concatenate((ew, potential_weight)),
         (np.concatenate((edst, potential_dst)), np.concatenate((esrc, potential_src)))),
        shape=(total + 1, total + 1),
    )
    # Zero-cost terminal sources are supplied directly because explicit zero
    # sparse edges are not consistently treated as edges across SciPy builds.
    zero_nodes = np.flatnonzero(np.isfinite(phi) & (phi == 0))
    terminal_nodes = np.unique(np.concatenate((g, zero_nodes)))
    zero_sources = (layer_ids[:, None] * n + terminal_nodes[None, :]).reshape(-1)
    source_indices = np.concatenate((zero_sources, np.asarray([super_node], dtype=np.int64)))
    if not len(terminal_nodes) and not len(finite_phi):
        costs = np.full(total, np.inf, dtype=np.float64)
        successor = np.full(total, -1, dtype=np.int64)
    else:
        costs_all, predecessor_all, _ = dijkstra(
            reverse, directed=True, indices=source_indices, min_only=True,
            return_predecessors=True,
        )
        costs = np.asarray(costs_all[:total], dtype=np.float64)
        successor = np.asarray(predecessor_all[:total], dtype=np.int64)
        successor[successor < 0] = -1
        # The zero-cost source rows point to themselves in SciPy's predecessor
        # convention; expose them as terminal nodes.
        successor[np.isin(np.arange(total), zero_sources)] = -1
    cost_layers = costs.reshape(layers, n)
    successor_layers = successor.reshape(layers, n)
    bridge_counts_flat = np.zeros(total, dtype=np.int16)
    finite_order = np.flatnonzero(np.isfinite(costs))
    finite_order = finite_order[np.lexsort((finite_order // n, costs[finite_order]))]
    for node in finite_order:
        nxt = int(successor[node])
        if nxt >= 0 and nxt < total:
            bridge_counts_flat[node] = bridge_counts_flat[nxt] + int(node // n != nxt // n)
    terminal_kind_flat = np.full(total, 255, dtype=np.uint8)
    zero_kind = np.zeros(n, dtype=np.uint8)
    zero_kind[zero_nodes] = kinds[zero_nodes]
    zero_kind[g] = 0
    zero_set = set(map(int, terminal_nodes))
    for node in finite_order:
        local = int(node % n)
        nxt = int(successor[node])
        if nxt == super_node:
            terminal_kind_flat[node] = kinds[local]
        elif nxt >= 0 and nxt < total:
            terminal_kind_flat[node] = terminal_kind_flat[nxt]
        elif local in zero_set:
            terminal_kind_flat[node] = zero_kind[local]
    terminal_kind = terminal_kind_flat.reshape(layers, n)
    terminal_kind[(terminal_kind == 0) & (bridge_counts_flat.reshape(layers, n) > 0)] = 1
    used = np.zeros(len(bsrc), dtype=bool)
    for layer in range(1, layers):
        used |= successor_layers[layer, bsrc] == ((layer - 1) * n + bdst)
    # Convert the virtual-sink successor to the documented terminal marker.
    successor_layers[successor_layers == super_node] = -1
    return LayeredPathSolution(cost_layers, successor_layers, bridge_counts_flat.reshape(layers, n), used, terminal_kind)
