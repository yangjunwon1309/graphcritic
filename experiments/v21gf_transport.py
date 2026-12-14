"""Stages for the Transport MH graph and flow experiment."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("V21GF_TRANSPORT_OUT",
                         ROOT / "outputs/robomimic/transport_mh/v21gf_tr/mh300"))
OLD = ROOT / "outputs/robomimic/transport_mh/v21t_mh_gc/graph"
SOURCE = Path("/home/yjw/.robomimic/transport/mh/low_dim_v15.hdf5")
CAN = ROOT / "outputs/robomimic/can_mh"
SQUARE = ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5"
OFFLINE_ROWS = 195800
WORKERS = min(13, max(1, int(os.environ.get("V21GF_WORKERS", "13"))))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def gate():
    import h5py
    from graphcritic.envs.robomimic import TRANSPORT_OBS_KEYS

    required = {
        SOURCE: "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347",
        OLD / "graph_targets.npz": "222f78a3b087a334abf44ea6a31a529ae93f4685161e5095f8196b3481833a41",
        CAN / "v21wb/data/wb_subset.hdf5": "a0ec63d1340d1f3ce26d93c64e290b1b04e30058ec7569c94fa74e6085e9d6cd",
        CAN / "v21gf_can/wb20/constants.json": "3901c7f144aa75d5e41d7a186ee82700d2f6ad3abc26bcf9129cfb77d41a2577",
        CAN / "v21gf_can/wb20/graph/states.npy": "c099369dc1f87926b0e6d49fe15b702e208b412fd9438dfbcc824bcf11794bc1",
        SQUARE: "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
        OLD / "cost_steps.npy": None, OLD / "node_rows.npy": None,
        OLD / "component_edges_upper.npy": None, OLD / "graph_report.json": None,
        CAN / "v21gf_can4/wb20/candidates/round_0/table.npz": None,
        CAN / "v21gf_can2/wb20/graph/neighbor_normalized.npy": None,
        CAN / "v21gf_can4/wb20/gates/s0.json": None,
    }
    inputs = {str(p): sha(p) for p in sorted(set(required) | set(OLD.iterdir())) if p.is_file()}
    missing = [str(p) for p in required if str(p) not in inputs]
    mismatches = {str(p): [expected, inputs[str(p)]] for p, expected in required.items()
                  if expected is not None and str(p) in inputs and inputs[str(p)] != expected}
    for name in ("v21t_gc_transport.py", "v21t_mh_gc_transport.py"):
        ref = f"origin/v2.1t-mh-gc:experiments/{name}"
        try:
            inputs[ref] = hashlib.sha256(git("show", ref).encode() + b"\n").hexdigest()
        except subprocess.CalledProcessError:
            missing.append(ref)
    shape = None
    if str(SOURCE) in inputs:
        with h5py.File(SOURCE, "r") as file:
            demos = file["data"]
            example = demos["demo_0"]
            shape = [len(demos), sum(len(d["actions"]) for d in demos.values()),
                     sum(example["obs"][k].shape[1] for k in TRANSPORT_OBS_KEYS),
                     example["actions"].shape[1]]
        if shape != [300, OFFLINE_ROWS, 59, 14]:
            mismatches[str(SOURCE) + " shape"] = [[300, OFFLINE_ROWS, 59, 14], shape]
    result = {"missing": missing, "mismatches": mismatches, "inputs": inputs, "shape": shape,
              "branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"),
              "compared_origin": git("rev-parse", "origin/v2.1oc"), "copied_comparison": False,
              "submodules": git("submodule", "status").splitlines(), "passed": not missing and not mismatches}
    write(OUT / "gates/input.json", result)
    if not result["passed"]:
        raise RuntimeError(f"Input gate failed: {missing}, {mismatches}")
    return result


def coordinate_probe():
    import h5py
    import numpy as np
    from graphcritic.envs.robomimic import TRANSPORT_OBS_KEYS
    from v21gf_task import TRANSPORT, apply, quat_to_mat, raw_state, transpose
    from v21gf_transport_env import make_env

    orders = ("xyzw", "wxyz")
    pairs = TRANSPORT.pairs
    env = make_env(SOURCE)
    raw = env.env
    try:
        with h5py.File(SOURCE, "r") as file:
            metadata = json.loads(file["data"].attrs["env_args"])
            names = sorted(file["data"], key=lambda name: int(name.removeprefix("demo_")))
            selected = [names[k] for k in (0, 100, 200)]
            checks = []
            bin_positions = []
            for name in names:
                bin_positions.append(file[f"data/{name}/obs/object"][0, 21:27].tolist())
            for name in selected:
                demo = file["data"][name]
                env.reset(options={"seed": 0})
                for frame in sorted(set(range(50)) | {100, 300}):
                    reconstructed = env.reset_to({"states": demo["states"][frame]})
                    recorded = np.concatenate([demo["obs"][key][frame] for key in TRANSPORT_OBS_KEYS])
                    site_recorded = recorded.copy()
                    check = {"demo": name, "frame": frame, "arms": {}, "objects": {}, "relative": []}
                    for index, (arm, robot) in enumerate(zip(TRANSPORT.arms, raw.robots)):
                        side, = robot.arms
                        site = raw.sim.data.site_xmat[robot.eef_site_id[side]].reshape(3, 3)
                        body = raw.sim.data.get_body_xmat(robot.robot_model.eef_name[side]).reshape(3, 3)
                        q = recorded[arm.quaternion]
                        site_q = np.asarray(demo["obs"][f"{arm.name}_eef_quat_site"][frame])
                        site_recorded[arm.quaternion] = site_q
                        check["arms"][arm.name] = {
                            "stored_body_to_site": {o: float(np.max(np.abs(quat_to_mat(q, o) - site))) for o in orders},
                            "stored_body_to_body": {o: float(np.max(np.abs(quat_to_mat(q, o) - body))) for o in orders},
                            "stored_site_to_site": {o: float(np.max(np.abs(quat_to_mat(site_q, o) - site))) for o in orders},
                        }
                    geometry = raw.transport
                    matrices = [raw.sim.data.body_xmat[i].reshape(3, 3)
                                for i in (geometry.payload_body_id, geometry.trash_body_id)]
                    matrices.append(raw.sim.data.geom_xmat[geometry.lid_handle_geom_ids[0]].reshape(3, 3))
                    for obj, matrix in zip(TRANSPORT.objects, matrices):
                        check["objects"][obj.name] = {
                            o: float(np.max(np.abs(quat_to_mat(recorded[obj.quaternion], o) - matrix))) for o in orders}
                    for p, (a, o) in enumerate(pairs):
                        arm, obj = TRANSPORT.arms[a], TRANSPORT.objects[o]
                        vec = recorded[obj.position] - recorded[arm.position]
                        relative = recorded[47 + 3*p:50 + 3*p]
                        check["relative"].append({
                            "world_max": float(np.max(np.abs(relative - vec))),
                            "eef_max": float(np.max(np.abs(relative - apply(transpose(
                                quat_to_mat(recorded[arm.quaternion], "xyzw")), vec)))),
                        })
                    check["raw_T_abs_diff"] = np.abs(raw_state(TRANSPORT, reconstructed) -
                                                     raw_state(TRANSPORT, site_recorded)).tolist()
                    checks.append(check)
            frames = [c for c in checks if c["frame"] in (0, 100, 300)]
            arm_max = {a.name: {
                kind: {order: max(c["arms"][a.name][kind][order] for c in frames) for order in orders}
                for kind in ("stored_body_to_site", "stored_body_to_body", "stored_site_to_site")
            } for a in TRANSPORT.arms}
            objects = {o.name: {order: max(c["objects"][o.name][order] for c in frames)
                                for order in orders} for o in TRANSPORT.objects}
            controllers = metadata["env_kwargs"]["controller_configs"]
            result = {"arm_max": arm_max, "object_max": objects, "saved_frames": frames,
                      "raw_T_max": np.max([c["raw_T_abs_diff"] for c in checks if c["frame"] < 50], axis=0).tolist(),
                      "bin_std": np.std(bin_positions, axis=0).tolist(), "controllers": controllers,
                      "robots": [r.robot_model.naming_prefix for r in raw.robots],
                      "robot_action_dims": [int(r.action_dim) for r in raw.robots],
                      "resolved_controllers": [r.part_controllers[r.arms[0]].__class__.__name__ for r in raw.robots],
                      "recorded_obs_keys": list(file[f"data/{selected[0]}/obs"]),
                      "evaluation_obs_keys": list(env.obs_keys),
                      "rows": len(checks)}
            write(OUT / "gates/coordinates.json", result)
            print(json.dumps({k: result[k] for k in ("arm_max", "object_max", "robot_action_dims")}), flush=True)
            if any(v["stored_site_to_site"]["xyzw"] > 1e-5 for v in arm_max.values()) or any(
                v["xyzw"] > 1e-5 for v in objects.values()
            ):
                raise RuntimeError("Restored site or object rotation failed the 1e-5 coordinate check")
        return result
    finally:
        env.close()


def table_for(round_id):
    from v21gf_candidates import CandTable
    from v21gf_transport_data import array, graph_dir

    folder = graph_dir(round_id) / "candidates"
    table = CandTable(**{key: array(folder, key) for key in
        ("cand_index", "cand_onew", "cand_C_self", "cand_C_succ", "cand_succ_index", "cand_is_online")})
    table.kappa = load(OUT / "constants.json")["kappa_T"]
    table.highest_precision = True
    return table


def build_table(round_id):
    import numpy as np
    from v21gf_candidates import build_candidate_table, load_candidate_table, query_candidates, same_query
    from v21gf_transport_data import array, graph_dir, save

    folder = graph_dir(round_id)
    offsets = array(folder, "offsets")
    sizes = np.diff(offsets)
    ids = np.repeat(np.arange(len(sizes)), sizes)
    frames = np.arange(offsets[-1]) - offsets[ids]
    rows = array(folder, "neighbor_normalized")
    table = build_candidate_table(rows, np.column_stack((ids, frames, sizes[ids])),
                                  array(folder, "cost_steps"), offline_rows=OFFLINE_ROWS)
    for key in ("cand_index", "cand_onew", "cand_C_self", "cand_C_succ", "cand_succ_index", "cand_is_online"):
        save(folder / "candidates", key, getattr(table, key))
    result = {"rows": len(rows), "candidates": len(table)}
    if round_id == 0:
        stats = load(OUT / "constants.json")
        selected = np.sort(np.random.default_rng(0).choice(len(rows), 1000, replace=False))
        t = table_for(0)
        first = query_candidates(rows[selected], t, stats["tau_T"], stats["kappa_T"])
        second = query_candidates(rows[selected], table_for(0), stats["tau_T"], stats["kappa_T"])
        result["T1"] = {"queries": len(selected), **same_query(first, second)}
        can4 = CAN / "v21gf_can4/wb20"
        can = load_candidate_table(can4 / "candidates/round_0/table.npz")
        can_rows = array(CAN / "v21gf_can2/wb20/graph", "neighbor_normalized")
        sample = np.sort(np.random.default_rng(0).choice(len(can_rows), 1000, replace=False))
        old = load(can4 / "gates/s0.json")
        q1 = query_candidates(can_rows[sample], can, old["tau_new"], old["kappa_new"])
        q2 = query_candidates(can_rows[sample], can, old["tau_new"], old["kappa_new"])
        result["Can_T1"] = {"queries": len(sample), **same_query(q1, q2)}
        metrics = ("idx16", "in_E", "energy16")
        if any(result["T1"][key] or result["Can_T1"][key] != old["T1"][key] for key in metrics):
            raise RuntimeError(f"Candidate-path check failed: {result}")
    return result


def offline_graph():
    import numpy as np
    from experiments import v21b_local_rate_graph as local, v21t_gc_transport as old
    from types import SimpleNamespace
    from v21gf_transport_data import array, graph_dir, save
    import v21gf_transport_graph as graphlib

    folder = graph_dir(0)
    original = array(folder, "graph_observations")
    geometry = old._canonical_transport_geometry(SimpleNamespace(observations=original),
        {"eef_selected": "xyzw"}, folder / "geometry_observations.npy")
    offsets, skills, success, goals = [array(folder, k) for k in ("offsets", "skill", "success", "goals")]
    graph = graphlib.build_offline(geometry, offsets, skills, folder)
    edges = graphlib.scan(graph)
    save(folder, "local_radii", graph["radii"])
    save(folder, "component_edges_upper", edges)
    c0, node, row = graphlib.costs(graph, edges, offsets, success, goals)
    for key, values in (("node_cost", node), ("cost_steps", row.astype(np.float32)), ("own_cost_steps", c0)):
        save(folder, key, values)
    original_cost = array(OLD, "cost_steps")
    difference = np.abs(original_cost.astype(np.float64) - row)
    accuracy = local._accuracy_check("transport", graph, edges, folder, component_spec=graphlib.COMPONENT_SPEC)
    u, v = edges.T
    distance = old._transport_distances(graph["components"], u, v)
    rho = float(np.max(distance / np.minimum(graph["radii"][u], graph["radii"][v]))) if len(edges) else 0.
    cross = int(np.count_nonzero(graph["node_demo"][u] != graph["node_demo"][v]))
    shortening = c0[graph["node_rows"]] - node
    shorter = shortening > 0
    cap = np.percentile(graph["radii"], 90, axis=0)
    save(folder, "radius_cap", cap)
    result = {"nodes": len(node), "workers": 10, "pairs": len(edges), "same": len(edges)-cross, "cross": cross,
              "shorter_rate": float(np.mean(shorter)),
              "shortening_p50_p90": np.percentile(shortening[shorter], [50, 90]).tolist() if np.any(shorter) else [],
              "row_difference_p50_p90_max": [*np.percentile(difference, [50, 90]).tolist(), float(difference.max())],
              "cost_sha256": sha(folder / "cost_steps.npy"),
              "cap": cap.tolist(), "epsilon": graphlib.EPS.tolist(), "accuracy_500": accuracy,
              "rho_max": rho, "row_c_le_c0": bool(np.all(row <= c0)), "finite_nodes": int(np.isfinite(node).sum())}
    write(OUT / "gates/graph_offline.json", result)
    if not accuracy["passed"] or rho > 1 or not result["row_c_le_c0"] or not np.all(np.isfinite(node)) or np.any(cap < graphlib.EPS):
        raise RuntimeError(f"Offline graph checks failed: {result}")
    return result


def main():
    stage = sys.argv[1]
    if stage == "coordinates":
        gate()
        result = coordinate_probe()
    elif stage == "states":
        from v21gf_transport_data import offline_data, regression
        result = {"state": offline_data(), "regression": regression()}
    elif stage == "offline_graph":
        result = offline_graph()
    elif stage == "calibration":
        from v21gf_transport_data import calibration
        result = calibration()
    elif stage.startswith("table_"):
        result = build_table(int(stage.split("_")[1]))
    elif stage.startswith("inverse_"):
        from v21gf_transport_learning import train_inverse
        result = train_inverse(int(stage.split("_")[1]))
    elif stage.startswith("p_"):
        from v21gf_transport_online import eval_policy
        result = eval_policy(int(stage.split("_")[1]), "planner")
    elif stage.startswith("label_"):
        from v21gf_transport_learning import relabel
        result = relabel(int(stage.split("_")[1]))
    elif stage.startswith("flow_train_"):
        from v21gf_transport_learning import shared_flow
        result = shared_flow().train_flow(int(stage.split("_")[2]))
    elif stage.startswith("flow_eval_"):
        from v21gf_transport_online import eval_policy
        _, _, r, step = stage.split("_")
        result = eval_policy(int(r), "flow", int(step))
    elif stage.startswith("collect_"):
        from v21gf_transport_online import collect_atomic
        result = collect_atomic(int(stage.split("_")[1]))
    elif stage.startswith("graph_"):
        from v21gf_o_run import augment_graph
        from v21gf_task import TRANSPORT
        from v21gf_transport_data import array, graph_dir
        from v21gf_transport_graph import COMPONENT_SPEC
        result = augment_graph(int(stage.split("_")[1]), COMPONENT_SPEC, array(graph_dir(0), "radius_cap"),
                               task_spec=TRANSPORT)
    elif stage.startswith("compare_"):
        from v21gf_transport_learning import compare
        result = compare(int(stage.split("_")[1]))
    elif stage == "report":
        from v21gf_transport_report import render
        result = render()
    else:
        raise ValueError(f"Unknown stage {stage}")
    write(OUT / "logs" / f"{stage}.result.json", result)


if __name__ == "__main__":
    main()
