"""Fail-only versus all-episode augmented graphs for v2.1pm."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
PS = ROOT / "outputs/robomimic/v21pf/transport_mh300/ps"
W_OUT = ROOT / "outputs/robomimic/v21pf/transport_mh300"


def workspace(variant: str) -> Path:
    if variant not in ("fail", "all"):
        raise ValueError(f"unknown augmentation variant: {variant}")
    return PS / "aug" / variant / "ws"


def configure(variant: str) -> Path:
    path = workspace(variant)
    os.environ["V21GF_TRANSPORT_OUT"] = str(path)
    os.environ.setdefault("V21GF_WORKERS", "1")
    return path


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ensure_link(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = source.resolve()
    if destination.is_symlink():
        if destination.resolve() != source:
            raise RuntimeError(f"workspace link points elsewhere: {destination} -> {destination.resolve()}")
        return
    if destination.exists():
        raise RuntimeError(f"refusing to replace workspace path: {destination}")
    destination.symlink_to(source, target_is_directory=source.is_dir())


def ensure_workspace(variant: str) -> Path:
    out = workspace(variant)
    out.mkdir(parents=True, exist_ok=True)
    links = {
        out / "graph": W_OUT / "graph",
        out / "constants.json": W_OUT / "constants.json",
        out / "gates/z_ranges.json": W_OUT / "gates/z_ranges.json",
        out / "inverse": W_OUT / "inverse",
    }
    for destination, source in links.items():
        if not source.exists():
            raise FileNotFoundError(source)
        _ensure_link(source, destination)
    return out


def _round_collection_source(variant: str, round_id: int) -> Path:
    if round_id == 1:
        return PS / "long300/collection_r1"
    return PS / "aug" / variant / "round_2/collection_full"


def prepare_filtered_collection(variant: str, round_id: int) -> dict:
    """Write the fail/all subset consumed by the graph builder."""
    out = ensure_workspace(variant)
    source = _round_collection_source(variant, round_id)
    destination = out / f"round_{round_id}/collection"
    source_episodes = _read_jsonl(source / "episodes.jsonl")
    selected = [episode for episode in source_episodes
                if variant == "all" or not bool(episode["success"])]
    selected.sort(key=lambda episode: int(episode["seed"]))
    if not selected:
        raise RuntimeError(f"no episodes selected for {variant} round {round_id}")
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for episode in selected:
        seed = int(episode["seed"])
        file = source / f"{seed}.npz"
        if not file.is_file():
            raise FileNotFoundError(file)
        shutil.copy2(file, destination / file.name)
    with (destination / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for episode in selected:
            stream.write(json.dumps(episode, ensure_ascii=False, allow_nan=False) + "\n")
    seed_list = [int(episode["seed"]) for episode in selected]
    success_count = sum(bool(episode["success"]) for episode in selected)
    env_step_sum = sum(int(episode["length"]) for episode in selected)
    pre = _json(source / "meta_pre.json") if (source / "meta_pre.json").is_file() else {}
    post = _json(source / "meta_post.json")
    common = {"seed_list": seed_list, "episodes": len(selected),
              "success_count": success_count, "env_step_sum": env_step_sum}
    pre.update(common)
    post.update(common)
    _write_json(destination / "meta_pre.json", pre)
    _write_json(destination / "meta_post.json", post)
    _write_json(destination / "summary.json", {
        **common, "source": str(source), "variant": variant, "round": round_id,
        "added_success_episodes": success_count,
        "added_failure_episodes": len(selected) - success_count,
    })
    return {"source": str(source), "directory": str(destination), **common,
            "added_success_episodes": success_count,
            "added_failure_episodes": len(selected) - success_count}


def _augment_filtered_graph(round_id: int, variant: str):
    """Copy of transport augment; meta validation accepts the selected subset size."""
    import numpy as np
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_graph as graphlib
    from v21gf_task import TRANSPORT

    out = workspace(variant)
    if transport.OUT.resolve() != out.resolve():
        raise RuntimeError(f"transport OUT mismatch: {transport.OUT} != {out}")
    folder = data.graph_dir(round_id)
    offline = data.graph_dir(0)
    previous = data.graph_dir(round_id - 1)
    old_obs, old_graph_obs, old_actions = [data.array(offline, key) for key in
                                           ("observations", "graph_observations", "actions")]
    offsets, skill, val, goals, successes = [data.array(offline, key).tolist() for key in
                                              ("offsets", "skill", "val_demo", "goals", "success")]
    offline_demos = len(offsets) - 1
    offline_rows = offsets[-1]
    trajectories = []
    for source_round in range(1, round_id + 1):
        collection = out / f"round_{source_round}/collection"
        meta = transport.load(collection / "meta_post.json")
        episodes = graphlib.load_episodes(collection / "episodes.jsonl")
        successes_count = sum(bool(episode["success"]) for episode in episodes)
        env_steps = sum(int(episode["length"]) for episode in episodes)
        if (meta.get("episodes") != len(episodes) or
                meta.get("success_count") != successes_count or
                meta.get("env_step_sum") != env_steps):
            raise RuntimeError(f"filtered collection metadata mismatch in {collection}")
        for episode in episodes:
            seed = int(episode["seed"])
            file = collection / f"{seed}.npz"
            trajectories.append((file, episode))
            offsets.append(offsets[-1] + int(episode["length"]) + 1)
            skill.append(6)
            val.append(False)
            successes.append(bool(episode["success"]))
            goals.append(offsets[-1] - 1 if episode["success"] else offsets[-1])
    offsets = np.asarray(offsets)
    n = int(offsets[-1])
    obs = data.allocate(folder, "observations", (n, TRANSPORT.obs_dim), "float64")
    graph_obs = data.allocate(folder, "graph_observations", obs.shape)
    actions = data.allocate(folder, "actions", (n, TRANSPORT.action_dim))
    phases = data.allocate(folder, "phase", (n, len(TRANSPORT.arms)), "bool")
    raw = data.allocate(folder, "raw_s", (n, data.STATE_DIM))
    obs[:offline_rows], graph_obs[:offline_rows], actions[:offline_rows] = old_obs, old_graph_obs, old_actions
    phases[:offline_rows], raw[:offline_rows] = [data.array(offline, key) for key in ("phase", "raw_s")]
    for (path, episode), lo, hi in zip(trajectories, offsets[offline_demos:-1],
                                        offsets[offline_demos + 1:]):
        with np.load(path, allow_pickle=False) as saved:
            site_obs = saved["observations"]
            arm_commands = np.vstack((saved["executed_actions"], np.zeros((1, TRANSPORT.action_dim))))
            body_obs = site_obs.copy()
            for arm_index, arm in enumerate(TRANSPORT.arms):
                body_obs[:, arm.quaternion] = saved["body_quaternions"][:, arm_index]
        sr, velocity, closed = data.trajectory(site_obs, arm_commands)
        obs[lo:hi], graph_obs[lo:hi] = site_obs, body_obs
        raw[lo:hi], actions[lo:hi], phases[lo:hi] = np.column_stack((sr, velocity)), arm_commands, closed
    for item in (obs, graph_obs, actions, raw, phases):
        item.flush()
    for key, values in (("offsets", offsets), ("skill", skill), ("val_demo", val),
                        ("goals", goals), ("success", successes)):
        data.save(folder, key, np.asarray(values))
    stats = transport.load(out / "constants.json")
    data.normalize_storage(folder, stats)
    previous_arrays = {key: data.array(previous, key) for key in
                       ("node_rows", "node_cost", "component_edges_upper")}
    graph, radius = graphlib.build_online(
        graph_obs, data.array(folder, "neighbor_normalized"), offsets, previous_arrays,
        data.array(offline, "local_radii"), data.array(offline, "radius_cap"), graphlib.COMPONENT_SPEC)
    before = len(previous_arrays["node_rows"])
    added = graphlib.scan(graph, before, component_spec=graphlib.COMPONENT_SPEC)
    edges = np.unique(np.concatenate((previous_arrays["component_edges_upper"], added)), axis=0)
    _, node_cost, row_cost = graphlib.costs(graph, edges, offsets, np.asarray(successes),
                                             np.asarray(goals))
    higher = node_cost[:before] > previous_arrays["node_cost"]
    same = graph["node_demo"][edges[:, 0]] == graph["node_demo"][edges[:, 1]]
    online_edges = edges[:, 1] >= len(data.array(offline, "node_rows"))
    on_off = (edges[:, 0] < len(data.array(offline, "node_rows"))) & online_edges
    on_on = edges[:, 0] >= len(data.array(offline, "node_rows"))
    for key, values in (("node_rows", graph["node_rows"]), ("node_demos", graph["node_demo"]),
                        ("node_cost", node_cost), ("local_radii", graph["radii"]),
                        ("component_edges_upper", edges), ("cost_steps", row_cost.astype(np.float32))):
        data.save(folder, key, values)
    result = {"nodes": len(node_cost), "workers": 8,
              "online_env_steps": int(n - offline_rows - len(trajectories)),
              "reachable_node_fraction": float(np.mean(np.isfinite(node_cost))), **radius,
              "bridges": {"online_offline": int(on_off.sum()),
                          "online_same_episode": int((on_on & same).sum()),
                          "online_cross_episode": int((on_on & ~same).sum())},
              "monotonic_violations": {
                  "offline": int(np.count_nonzero(higher[:len(data.array(offline, "node_rows"))])),
                  "online": int(np.count_nonzero(higher[len(data.array(offline, "node_rows")):]))}}
    transport.write(folder / "summary.json", result)
    if radius["cap_violations"] or np.any(higher):
        raise RuntimeError(f"Online graph check failed: {result}")
    return result


def run_graph_stage(variant: str, round_id: int) -> dict:
    out = configure(variant)
    ensure_workspace(variant)
    collection_info = prepare_filtered_collection(variant, round_id)
    graph_directory = out / f"round_{round_id}/graph"
    if graph_directory.exists():
        shutil.rmtree(graph_directory)
    # The configured output is applied before these imports, since all three
    # modules capture V21GF_TRANSPORT_OUT at import time.
    import v21gf_transport as transport
    import v21gf_transport_data as data
    import v21gf_transport_graph as graphlib

    if transport.OUT.resolve() != out.resolve():
        raise RuntimeError(f"transport OUT mismatch: {transport.OUT} != {out}")
    cap = data.array(data.graph_dir(0), "radius_cap")
    result = _augment_filtered_graph(round_id, variant)
    table_result = transport.build_table(round_id)
    table = transport.table_for(round_id)
    graph_summary = data.graph_dir(round_id) / "summary.json"
    if not graph_summary.is_file():
        raise FileNotFoundError(graph_summary)
    result.update({"variant": variant, "round": int(round_id),
                   "component_spec": graphlib.COMPONENT_SPEC["name"] if "name" in graphlib.COMPONENT_SPEC else "transport",
                   "radius_cap_components": int(cap.shape[0]),
                   "candidate_rows": int(table_result["candidates"]),
                   "online_candidate_rows": int(table.cand_is_online.sum()),
                   "added_episodes": collection_info["episodes"],
                   "added_success_episodes": collection_info["added_success_episodes"],
                   "added_failure_episodes": collection_info["added_failure_episodes"],
                   "collection": collection_info})
    _write_json(out / f"round_{round_id}/graph_stage_summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("fail", "all"), required=True)
    parser.add_argument("--round", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    result = run_graph_stage(args.variant, args.round)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
