"""Transport exact local-rate graph, using the v2.1t component definitions."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from experiments import v21b_local_rate_graph as local
from experiments import v21t_gc_transport as transport

COMPONENT_SPEC = transport.COMPONENT_SPEC
EPS = transport.EPS


def node_layout(offsets):
    groups = [np.arange(lo, hi, 5, dtype=np.int64) for lo, hi in zip(offsets[:-1], offsets[1:])]
    counts = np.asarray([len(group) for group in groups])
    limits = np.r_[0, np.cumsum(counts)]
    demo_nodes = [np.arange(lo, hi) for lo, hi in zip(limits[:-1], limits[1:])]
    demo = np.repeat(np.arange(len(groups), dtype=np.int32), counts)
    rows = np.concatenate(groups)
    return {"node_rows": rows, "node_demo": demo, "node_frames": rows - offsets[demo],
            "demo_nodes": demo_nodes}


def scan(graph, minimum_endpoint=0, *, block_rows=512):
    """Exact upper-triangle scan with the original component rejection order."""
    x, radii = graph["components"], graph["radii"]
    frames, demo = graph["node_frames"], graph["node_demo"]
    n = len(x)
    chunks = []
    for start in range(0, n, block_rows):
        stop = min(n, start + block_rows)
        for lo in range(start, stop, 32):
            rows = np.arange(lo, min(stop, lo + 32))
            cols = np.arange(max(lo + 1, minimum_endpoint), n)
            ai, aj = np.nonzero(cols[None, :] > rows[:, None])
            i, j = rows[ai], cols[aj]
            allowed = ~((demo[i] == demo[j]) & (frames[j] - frames[i] == 5))
            i, j = i[allowed], j[allowed]
            for component in transport.FAIL_ORDER:
                if not len(i):
                    break
                distance = transport._transport_distance_one(x, i, j, component)
                keep = distance <= np.minimum(radii[i, component], radii[j, component])
                i, j = i[keep], j[keep]
            if len(i):
                chunks.append(np.column_stack((i, j)).astype(np.int32))
        if start % 4096 == 0:
            print(f"bridge scan {stop}/{n}", flush=True)
    return np.concatenate(chunks) if chunks else np.empty((0, 2), dtype=np.int32)


def radius_cap(radii, cap):
    before = np.asarray(radii, dtype=np.float64)
    after = np.minimum(before, cap)
    return after, {
        "cap_violations": int(np.count_nonzero(after > cap)),
        "capped_fraction_by_component": np.mean(before > cap, axis=0).tolist(),
        "pre_cap_online_p50": np.median(before, axis=0).tolist(),
        "post_cap_online_p50": np.median(after, axis=0).tolist(),
    }


def build_offline(observations, offsets, skills, directory):
    from v21gf_data import ScopeWatch

    # Original five-frame feature construction and temporal component rates.
    dataset = SimpleNamespace(observations=observations, demo_offsets=offsets, demo_skill=skills)
    return local._node_graph("transport", dataset, observations, "xyzw", "xyzw",
                             directory, ScopeWatch(), COMPONENT_SPEC)


def build_online(observations, normalized, offsets, prev, offline_radii, cap):
    graph = node_layout(offsets)
    rows, demos = graph["node_rows"], graph["node_demo"]
    previous_count = len(prev["node_rows"])
    if not np.array_equal(rows[:previous_count], prev["node_rows"]):
        raise RuntimeError("Previously recorded graph nodes changed order")
    graph["components"] = transport._transport_component_state(observations[rows], "xyzw", "xyzw")
    x = graph["components"]
    delta = np.zeros((len(rows), len(EPS)))
    src = np.flatnonzero(demos[:-1] == demos[1:])
    distances = transport._transport_distances(x, src, src + 1)
    delta[src] = distances
    delta[src+1] = np.maximum(delta[src+1], distances)
    indexes = np.maximum(rows[:, None] - np.arange(4, -1, -1), offsets[demos, None])
    features = normalized[indexes].reshape(len(rows), -1)
    tree = cKDTree(features)
    _, nearest = tree.query(features[len(offline_radii):], k=17, workers=8)
    online_ids = np.arange(len(offline_radii), len(rows))
    nearest = np.where(nearest == online_ids[:, None], len(rows), nearest)
    idx = np.argsort(nearest == len(rows), axis=1, kind="stable")[:, :16]
    nearest = np.take_along_axis(nearest, idx, axis=1)
    online, info = radius_cap(np.maximum(delta[nearest].mean(axis=1), EPS), cap)
    graph["radii"] = np.concatenate((offline_radii, online))
    return graph, info


def costs(graph, edges, offsets, success, goals):
    node, _ = local._graph_costs(graph, edges, goals, offsets, 5, "local", success_by_demo=success)
    c0, row = local._row_costs(node, graph, goals, offsets, int(offsets[-1]), success_by_demo=success)
    return c0, node, row
