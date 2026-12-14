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


def scan(graph, minimum_endpoint=0, *, component_spec=COMPONENT_SPEC, block_rows=512):
    """Exact upper-triangle scan with the original component rejection order."""
    x, radii = graph["components"], graph["radii"]
    frames, demo = graph["node_frames"], graph["node_demo"]
    n = len(x)
    distance_one = component_spec["distance_one_fn"]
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
            for component in component_spec["fail_order"]:
                if not len(i):
                    break
                distance = distance_one(x, i, j, component)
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
                             directory, ScopeWatch(), COMPONENT_SPEC, knn_workers=10)


def build_online(observations, normalized, offsets, prev, offline_radii, cap, component_spec):
    graph = node_layout(offsets)
    rows, demos = graph["node_rows"], graph["node_demo"]
    previous_count = len(prev["node_rows"])
    if not np.array_equal(rows[:previous_count], prev["node_rows"]):
        raise RuntimeError("Previously recorded graph nodes changed order")
    graph["components"] = component_spec["state_fn"](observations[rows], "xyzw", "xyzw")
    x = graph["components"]
    eps = np.asarray(component_spec["eps"])
    count = int(component_spec["M"])
    delta = np.zeros((len(rows), len(eps)))
    src = np.flatnonzero(demos[:-1] == demos[1:])
    distances = component_spec["distance_fn"](x, src, src + 1)
    delta[src] = distances
    delta[src+1] = np.maximum(delta[src+1], distances)
    indexes = np.maximum(rows[:, None] - np.arange(4, -1, -1), offsets[demos, None])
    features = normalized[indexes].reshape(len(rows), -1)
    tree = cKDTree(features)
    _, nearest = tree.query(features[len(offline_radii):], k=count+1, workers=8)
    online_ids = np.arange(len(offline_radii), len(rows))
    nearest = np.where(nearest == online_ids[:, None], len(rows), nearest)
    idx = np.argsort(nearest == len(rows), axis=1, kind="stable")[:, :count]
    nearest = np.take_along_axis(nearest, idx, axis=1)
    online, info = radius_cap(np.maximum(delta[nearest].mean(axis=1), eps), cap)
    graph["radii"] = np.concatenate((offline_radii, online))
    return graph, info


def costs(graph, edges, offsets, success, goals):
    node, _ = local._graph_costs(graph, edges, goals, offsets, 5, "local", success_by_demo=success)
    c0, row = local._row_costs(node, graph, goals, offsets, int(offsets[-1]), success_by_demo=success)
    return c0, node, row


def augment(round_id, task_spec, component_spec, online_radius_cap):
    """Extend the offline graph without recomputing any offline bridge or radius."""
    from v21gf_transport import OUT, load, write
    import v21gf_transport_data as data

    folder = data.graph_dir(round_id)
    offline = data.graph_dir(0)
    previous = data.graph_dir(round_id-1)
    old_obs, old_graph_obs, old_actions = [data.array(offline, k) for k in
                                          ("observations", "graph_observations", "actions")]
    offsets, skill, val, goals, successes = [data.array(offline, k).tolist() for k in
                                             ("offsets", "skill", "val_demo", "goals", "success")]
    offline_demos = len(offsets)-1
    offline_rows = offsets[-1]
    trajectories = []
    for r in range(1, round_id+1):
        collection = OUT / f"round_{r}/collection"
        meta = load(collection / "meta_post.json")
        if meta["episodes"] != 50:
            raise RuntimeError(f"Incomplete collection round {r}")
        for episode in (load_episodes(collection / "episodes.jsonl")):
            seed = episode["seed"]
            file = collection / f"{seed}.npz"
            trajectories.append((file, episode))
            # Include the terminal observation so successful episodes can reach it.
            offsets.append(offsets[-1]+episode["length"]+1)
            skill.append(6)
            val.append(False)
            successes.append(episode["success"])
            goals.append(offsets[-1]-1 if episode["success"] else offsets[-1])
    offsets = np.asarray(offsets)
    n = int(offsets[-1])
    obs = data.allocate(folder, "observations", (n, task_spec.obs_dim), "float64")
    graph_obs = data.allocate(folder, "graph_observations", obs.shape)
    actions = data.allocate(folder, "actions", (n, task_spec.action_dim))
    phases = data.allocate(folder, "phase", (n, len(task_spec.arms)), "bool")
    raw = data.allocate(folder, "raw_s", (n, data.STATE_DIM))
    obs[:offline_rows], graph_obs[:offline_rows], actions[:offline_rows] = old_obs, old_graph_obs, old_actions
    phases[:offline_rows], raw[:offline_rows] = [data.array(offline, k) for k in ("phase", "raw_s")]
    for (path, episode), lo, hi in zip(trajectories, offsets[offline_demos:-1], offsets[offline_demos+1:]):
        with np.load(path, allow_pickle=False) as saved:
            site_obs = saved["observations"]
            arm_commands = np.vstack((saved["executed_actions"], np.zeros((1, task_spec.action_dim))))
            body_obs = site_obs.copy()
            for a, arm in enumerate(task_spec.arms):
                body_obs[:, arm.quaternion] = saved["body_quaternions"][:, a]
        sr, u, closed = data.trajectory(site_obs, arm_commands)
        obs[lo:hi], graph_obs[lo:hi] = site_obs, body_obs
        raw[lo:hi], actions[lo:hi], phases[lo:hi] = np.column_stack((sr, u)), arm_commands, closed
    for item in (obs, graph_obs, actions, raw, phases):
        item.flush()
    for key, values in (("offsets", offsets), ("skill", skill), ("val_demo", val),
                        ("goals", goals), ("success", successes)):
        data.save(folder, key, np.asarray(values))
    stats = load(OUT / "constants.json")
    data.normalize_storage(folder, stats)
    prev = {key: data.array(previous, key) for key in ("node_rows", "node_cost", "component_edges_upper")}
    graph, radius = build_online(graph_obs, data.array(folder, "neighbor_normalized"), offsets, prev,
                                 data.array(offline, "local_radii"), online_radius_cap, component_spec)
    before = len(prev["node_rows"])
    added = scan(graph, before, component_spec=component_spec)
    edges = np.unique(np.concatenate((prev["component_edges_upper"], added)), axis=0)
    c0, node, row = costs(graph, edges, offsets, successes, goals)
    n_offline = len(data.array(offline, "node_rows"))
    old_cost = prev["node_cost"]
    higher = node[:before] > old_cost
    same = graph["node_demo"][edges[:, 0]] == graph["node_demo"][edges[:, 1]]
    online_edges = edges[:, 1] >= n_offline
    on_off = (edges[:, 0] < n_offline) & online_edges
    on_on = edges[:, 0] >= n_offline
    for key, values in (("node_rows", graph["node_rows"]), ("node_demos", graph["node_demo"]),
                        ("node_cost", node), ("local_radii", graph["radii"]),
                        ("component_edges_upper", edges), ("cost_steps", row.astype(np.float32))):
        data.save(folder, key, values)
    result = {"nodes": len(node), "workers": 8, "online_env_steps": n - offline_rows - len(trajectories),
              "reachable_node_fraction": float(np.mean(np.isfinite(node))), **radius,
              "bridges": {"online_offline": int(on_off.sum()), "online_same_episode": int((on_on & same).sum()),
                          "online_cross_episode": int((on_on & ~same).sum())},
              "monotonic_violations": {"offline": int(higher[:n_offline].sum()),
                                       "online": int(higher[n_offline:].sum())}}
    write(folder / "summary.json", result)
    if radius["cap_violations"] or np.any(higher):
        raise RuntimeError(f"Online graph check failed: {result}")
    return result


def load_episodes(path):
    import json
    return sorted((json.loads(line) for line in path.read_text().splitlines()), key=lambda value: value["seed"])
