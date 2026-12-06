"""v2.1gf-tr2 stages: reuse the tr graph, repair perturbation stats and goals."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from v21gf_transport import CAN, OFFLINE_ROWS, OUT, ROOT, SOURCE, git, load, sha, write
import v21gf_transport_data as data

BASE = ROOT / "outputs/robomimic/transport_mh/v21gf_tr/mh300"
EXPECTED_SOURCE = "b54d650e1048b132f160b349b3b36bb9e008ddb4093913700bbee422c6ae4347"
EXPECTED_COST = "53d823d7fa780283bcb84a86de1b06987c2a46e4af35febc7a39daa884ff5cde"
EXPECTED_SUBMODULES = {
    "third_party/qc": "d2d62340b7dc3149f04a640870352f95ca5ab1e8",
    "third_party/fql": "e8cd16eb490332924dfa2492097219f181765933",
    "third_party/dqc": "f9ba3c71e479cac163e34de3a9f69f19813de4fd",
}


def _hash_text(text):
    return hashlib.sha256((text + "\n").encode()).hexdigest()


def input_gate():
    import h5py
    from graphcritic.envs.robomimic import TRANSPORT_OBS_KEYS

    graph = BASE / "graph"
    paths = [
        SOURCE,
        *(graph / f"{name}.npy" for name in (
            "cost_steps", "local_radii", "node_rows", "node_cost", "component_edges_upper",
            "offsets", "success", "goals", "observations", "raw_s", "normalized",
            "neighbor_normalized", "phase", "val_demo", "radius_cap")),
        *(graph / "candidates" / f"{name}.npy" for name in (
            "cand_index", "cand_onew", "cand_C_self", "cand_C_succ", "cand_succ_index", "cand_is_online")),
        BASE / "constants.json", BASE / "gates/coordinates.json", BASE / "gates/states.json",
        BASE / "gates/phase_unit.json", BASE / "gates/regression.json", BASE / "gates/graph_offline.json",
        BASE / "logs/table_0.result.json",
        CAN / "v21wb/data/wb_subset.hdf5", CAN / "v21gf_can/wb20/constants.json",
        CAN / "v21gf_can/wb20/graph/states.npy", CAN / "v21gf_can2/wb20/graph/neighbor_normalized.npy",
        CAN / "v21gf_can4/wb20/candidates/round_0/table.npz", CAN / "v21gf_can4/wb20/gates/s0.json",
        ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5",
    ]
    files = {}
    missing = []
    for path in paths:
        if not path.is_file():
            missing.append(str(path))
        else:
            files[str(path)] = sha(path)
    mismatches = {}
    if files.get(str(SOURCE)) != EXPECTED_SOURCE:
        mismatches[str(SOURCE)] = [EXPECTED_SOURCE, files.get(str(SOURCE))]
    if files.get(str(graph / "cost_steps.npy")) != EXPECTED_COST:
        mismatches[str(graph / "cost_steps.npy")] = [EXPECTED_COST, files.get(str(graph / "cost_steps.npy"))]

    shape = None
    if str(SOURCE) in files:
        with h5py.File(SOURCE, "r") as h5:
            demos = sorted(h5["data"], key=lambda n: int(n.removeprefix("demo_")))
            shape = [len(demos), sum(len(h5[f"data/{d}/actions"]) for d in demos),
                     sum(h5[f"data/{demos[0]}/obs/{k}"].shape[1] for k in TRANSPORT_OBS_KEYS),
                     h5[f"data/{demos[0]}/actions"].shape[1]]
        if shape != [300, 195800, 59, 14]:
            mismatches["source_shape"] = [[300, 195800, 59, 14], shape]

    submodule_heads = {}
    for repo, expected in EXPECTED_SUBMODULES.items():
        head = git("-C", repo, "rev-parse", "HEAD")
        submodule_heads[repo] = {"head": head, "expected": expected}
        if head != expected:
            mismatches[repo] = [expected, head]
    repo_states = {repo: git("-C", repo, "status", "--porcelain")
                   for repo in (".", "third_party/qc", "third_party/fql", "third_party/dqc")}
    dirty = {repo: value for repo, value in repo_states.items() if value}
    if git("branch", "--show-current") != "v2.1oc":
        mismatches["branch"] = ["v2.1oc", git("branch", "--show-current")]
    if git("merge-base", "--is-ancestor", "2aad362", "HEAD") != "":
        mismatches["ancestor_2aad362"] = [True, False]
    if dirty:
        mismatches["dirty_repositories"] = dirty
    if git("submodule", "status").splitlines() and any(
        line[:1] in "+-U" for line in git("submodule", "status").splitlines()
    ):
        mismatches["submodule_pointer_state"] = git("submodule", "status").splitlines()
    try:
        refs = {
            f"origin/v2.1t-mh-gc:experiments/{name}": _hash_text(git(
                "show", f"origin/v2.1t-mh-gc:experiments/{name}"))
            for name in ("v21t_gc_transport.py", "v21t_mh_gc_transport.py")
        }
    except Exception as exc:
        refs = {"error": repr(exc)}
        missing.append("origin/v2.1t-mh-gc Transport graph source")

    result = {
        "passed": not missing and not mismatches,
        "missing": missing, "mismatches": mismatches, "files": files,
        "source_shape": shape, "branch": git("branch", "--show-current"),
        "head": git("rev-parse", "HEAD"), "origin_v2_1oc": git("rev-parse", "origin/v2.1oc"),
        "ancestor_2aad362": True, "submodule_heads": submodule_heads,
        "repo_states": repo_states, "reference_source_sha256": refs,
        "base_graph": str(graph), "reused_round_1_to_4_weights_labels": False,
        "output": str(OUT),
    }
    write(OUT / "gates/input.json", result)
    if not result["passed"]:
        raise RuntimeError(f"v2.1gf-tr2 input gate failed: missing={missing}; mismatches={mismatches}")
    return result


def prepare():
    """Link immutable round-0 inputs and copy only the frozen scalar/stat record."""
    OUT.mkdir(parents=True, exist_ok=True)
    graph_link = OUT / "graph"
    if graph_link.is_symlink():
        if graph_link.resolve() != (BASE / "graph").resolve():
            raise RuntimeError(f"Unexpected graph symlink target: {graph_link.resolve()}")
    elif graph_link.exists():
        raise RuntimeError(f"Refusing to replace existing non-symlink: {graph_link}")
    else:
        graph_link.symlink_to(BASE / "graph", target_is_directory=True)
    shutil.copy2(BASE / "constants.json", OUT / "constants.json")
    reuse = OUT / "reused/gates"
    reuse.mkdir(parents=True, exist_ok=True)
    for name in ("coordinates.json", "states.json", "phase_unit.json", "regression.json", "graph_offline.json"):
        shutil.copy2(BASE / "gates" / name, reuse / name)
    return {"graph_link": str(graph_link), "target": str(graph_link.resolve()),
            "graph_read_only_source": str(BASE / "graph"),
            "constants_sha256": sha(OUT / "constants.json"),
            "reused_gate_files": sorted(p.name for p in reuse.iterdir())}


def reuse_check():
    from v21gf_candidates import query_candidates, same_query, load_candidate_table
    from v21gf_transport import table_for

    constants = load(OUT / "constants.json")
    tau, kappa = float(constants["tau_T"]), float(constants["kappa_T"])
    radii = data.array(BASE / "graph", "local_radii")
    expected_cap = np.percentile(radii, 90, axis=0)
    saved_cap = data.array(BASE / "graph", "radius_cap")
    cap_difference = float(np.max(np.abs(expected_cap-saved_cap)))
    if round(tau, 7) != 7.6383539 or round(kappa, 7) != 6.1125458 or cap_difference != 0:
        raise RuntimeError(f"Reused calibration mismatch: tau={tau}, kappa={kappa}, cap_diff={cap_difference}")
    return {"tau_T": tau, "kappa_T": kappa, "cap_k": np.asarray(saved_cap).tolist(),
            "cap_k_max_abs_difference": cap_difference, "offline_graph_nodes": int(len(data.array(BASE / "graph", "node_rows")))}


def table0_check():
    from v21gf_candidates import query_candidates, same_query, load_candidate_table
    from v21gf_transport import table_for

    table = table_for(0)
    q_all = data.array(BASE / "graph", "neighbor_normalized")
    selected = np.sort(np.random.default_rng(0).choice(len(q_all), 1000, replace=False))
    q = q_all[selected]
    first = query_candidates(q, table, float(load(OUT / "constants.json")["tau_T"]), table.kappa)
    second = query_candidates(q, table, float(load(OUT / "constants.json")["tau_T"]), table.kappa)
    transport_result = {"queries": len(selected), **same_query(first, second)}
    can4 = CAN / "v21gf_can4/wb20"
    can_table = load_candidate_table(can4 / "candidates/round_0/table.npz")
    can_rows = data.array(CAN / "v21gf_can2/wb20/graph", "neighbor_normalized")
    can_selected = np.sort(np.random.default_rng(0).choice(len(can_rows), 1000, replace=False))
    old_gate = load(can4 / "gates/s0.json")
    can_first = query_candidates(can_rows[can_selected], can_table, old_gate["tau_new"], old_gate["kappa_new"])
    can_second = query_candidates(can_rows[can_selected], can_table, old_gate["tau_new"], old_gate["kappa_new"])
    can_result = {"queries": len(can_selected), **same_query(can_first, can_second)}
    base = load(BASE / "logs/table_0.result.json")
    expected_transport, expected_can = base["T1"], base["Can_T1"]
    keys = ("idx16", "in_E", "energy16")
    equal = (all(transport_result[k] == expected_transport[k] for k in keys)
             and all(can_result[k] == expected_can[k] for k in keys))
    result = {"Transport": transport_result, "Can_WB20": can_result,
              "v21gf_tr_T1": expected_transport, "v21gf_tr_Can_T1": expected_can,
              "same_as_v21gf_tr": equal}
    write(OUT / "gates/T1.json", result)
    if not equal:
        raise RuntimeError(f"T1 replay differs from v2.1gf-tr: {result}")
    return result


def task_regression():
    from v21gf_task import TRANSPORT, goal, log_rotation, quat_to_mat, transpose

    old_regression = data.regression(include_phase=False)
    graph = BASE / "graph"
    obs = data.array(graph, "observations")
    offsets = data.array(graph, "offsets")
    rng_source, rng_target = np.random.default_rng(0), np.random.default_rng(1)
    source_rows = rng_source.integers(0, OFFLINE_ROWS, size=1000, dtype=np.int64)
    source_demo = np.searchsorted(offsets, source_rows, side="right")-1
    demo_count = len(offsets) - 1
    target_demo = rng_target.integers(0, demo_count - 1, size=len(source_rows))
    target_demo += (target_demo >= source_demo)
    target_rows = np.empty_like(source_rows)
    for i, d in enumerate(target_demo):
        target_rows[i] = offsets[d] + rng_target.integers(0, offsets[d+1]-offsets[d])
    current, target, phase = obs[source_rows], obs[target_rows], data.array(graph, "phase")[source_rows]
    legacy = goal(TRANSPORT, current, target, phase)
    revised = goal(TRANSPORT, current, target, phase, reference_distance=0.10)
    z_old, z_new, modes = legacy[0], revised[0], revised[3]
    world_position_error, world_rotation_error, object_error = [], [], []
    for arm_id, arm in enumerate(TRANSPORT.arms):
        base = arm_id * 8
        world = modes[:, arm_id]
        if np.any(world):
            re = quat_to_mat(current[world, arm.quaternion], arm.order)
            rw = quat_to_mat(target[world, arm.quaternion], arm.order)
            expected_dp = target[world, arm.position]-current[world, arm.position]
            expected_dr = log_rotation(rw @ transpose(re))
            world_position_error.append(float(np.max(np.abs(z_new[world, base:base+3]-expected_dp))))
            world_rotation_error.append(float(np.max(np.abs(z_new[world, base+3:base+6]-expected_dr))))
        else:
            world_position_error.append(0.0)
            world_rotation_error.append(0.0)
        object = ~world
        object_error.append(float(np.max(np.abs(z_new[object, base:base+8]-z_old[object, base:base+8])))
                            if np.any(object) else 0.0)
    result = {
        "pair_count": 1000, "source_seed": 0, "target_seed": 1,
        "world_position_max_abs_error_by_arm": world_position_error,
        "world_rotation_max_abs_error_by_arm": world_rotation_error,
        "object_mode_vs_reference_none_max_abs_error_by_arm": object_error,
        "world_mode_count_by_arm": modes.sum(axis=0).astype(int).tolist(),
        "object_mode_count_by_arm": (~modes).sum(axis=0).astype(int).tolist(),
        "can_square_regression": old_regression,
    }
    write(OUT / "gates/regression_tr2.json", result)
    values = world_position_error + world_rotation_error + object_error
    values += [float(x) for task in ("can", "square") for x in old_regression[task]["max_abs"].values()]
    if max(values) > 1e-12:
        raise RuntimeError(f"M2 goal or Can/Square regression failed: {result}")
    return result


def _dist_bucket(distance):
    if distance <= 0.10:
        return "le_0.10"
    if distance <= 0.20:
        return "0.10_to_0.20"
    return "gt_0.20"


def goal_difference():
    from v21gf_candidates import query_candidates
    from v21gf_transport import table_for
    from v21gf_task import TRANSPORT, goal

    graph = BASE / "graph"
    obs, phase, offsets = (data.array(graph, k) for k in ("observations", "phase", "offsets"))
    pairs = data.pair_rows(offsets)
    selected = np.sort(np.random.default_rng(0).choice(pairs, size=5000, replace=False))
    table = table_for(0)
    q = data.array(graph, "neighbor_normalized")[selected]
    cand = query_candidates(q, table, float(load(OUT / "constants.json")["tau_T"]), table.kappa)
    target_by_bucket = {(a.name, b): {"position": [], "rotation": []}
                        for a in TRANSPORT.arms for b in ("le_0.10", "0.10_to_0.20", "gt_0.20")}
    ref_by_bucket = {(a.name, b): {"position": [], "rotation": []}
                     for a in TRANSPORT.arms for b in ("le_0.10", "0.10_to_0.20", "gt_0.20")}
    counts = {k: 0 for k in target_by_bucket}
    offsets_arr = np.asarray(offsets)
    total_pairs = 0
    for start in range(0, len(selected), 96):
        query_rows = selected[start:start+96]
        positions = cand.idx16[start:start+len(query_rows)]
        valid = positions >= 0
        candidate_rows = table.cand_index[positions]
        candidate_demos = np.searchsorted(offsets_arr, candidate_rows, side="right")-1
        query_demos = np.searchsorted(offsets_arr, query_rows, side="right")-1
        other_demo = valid & (candidate_demos != query_demos[:, None])
        q_index, slot = np.nonzero(other_demo)
        if not len(q_index):
            continue
        src_rows = query_rows[q_index]
        dst_rows = table.cand_succ_index[positions[q_index, slot]]
        qobs, tobs, qphase = obs[src_rows], obs[dst_rows], phase[src_rows]
        old_z = goal(TRANSPORT, qobs, tobs, qphase)[0]
        new_z, _, distances, _ = goal(TRANSPORT, qobs, tobs, qphase, reference_distance=0.10)
        total_pairs += len(q_index)
        for arm_id, arm in enumerate(TRANSPORT.arms):
            base = arm_id*8
            dp = np.linalg.norm(old_z[:, base:base+3]-new_z[:, base:base+3], axis=1)
            dr = np.linalg.norm(old_z[:, base+3:base+6]-new_z[:, base+3:base+6], axis=1)
            buckets = np.asarray([_dist_bucket(d) for d in distances[:, arm_id]])
            for b in ("le_0.10", "0.10_to_0.20", "gt_0.20"):
                mask = buckets == b
                target_by_bucket[(arm.name, b)]["position"].extend(dp[mask].tolist())
                target_by_bucket[(arm.name, b)]["rotation"].extend(dr[mask].tolist())
                counts[(arm.name, b)] += int(mask.sum())

    # Same-demo (j, j+5) reference rows use the same 5,000 query indices.
    same_z_old = goal(TRANSPORT, obs[selected], obs[selected+5], phase[selected])[0]
    same_z_new, _, same_d, _ = goal(TRANSPORT, obs[selected], obs[selected+5], phase[selected], reference_distance=0.10)
    for arm_id, arm in enumerate(TRANSPORT.arms):
        base = arm_id*8
        dp = np.linalg.norm(same_z_old[:, base:base+3]-same_z_new[:, base:base+3], axis=1)
        dr = np.linalg.norm(same_z_old[:, base+3:base+6]-same_z_new[:, base+3:base+6], axis=1)
        buckets = np.asarray([_dist_bucket(d) for d in same_d[:, arm_id]])
        for b in ("le_0.10", "0.10_to_0.20", "gt_0.20"):
            mask = buckets == b
            ref_by_bucket[(arm.name, b)]["position"].extend(dp[mask].tolist())
            ref_by_bucket[(arm.name, b)]["rotation"].extend(dr[mask].tolist())

    def summarize(source):
        result = []
        for key, values in source.items():
            p, r = values["position"], values["rotation"]
            result.append({"arm": key[0], "distance_bin_m": key[1], "pairs": len(p),
                           "position_delta_p50_p90_m": np.percentile(p, [50, 90]).tolist() if p else [None, None],
                           "rotation_delta_p50_p90_rad": np.percentile(r, [50, 90]).tolist() if r else [None, None]})
        return result
    output = {"query_count": len(selected), "other_demo_candidate_pair_count": total_pairs,
              "threshold_m": 0.10, "other_demo": summarize(target_by_bucket),
              "same_demo_reference": summarize(ref_by_bucket)}
    write(OUT / "diagnostics/goal_difference.json", output)
    return output


def main():
    stage = sys.argv[1]
    if stage == "input":
        result = input_gate()
    elif stage == "prepare":
        result = prepare()
    elif stage == "reuse":
        result = reuse_check()
    elif stage == "table_0":
        result = table0_check()
    elif stage == "regression":
        result = task_regression()
    elif stage == "calibration":
        result = data.calibration_tr2()
    elif stage == "diagnostics":
        result = goal_difference()
    elif stage == "report":
        from v21gf_transport_tr2_report import render
        result = render()
    else:
        from v21gf_transport import main as transport_main
        transport_main()
        return
    write(OUT / "logs" / f"{stage}.result.json", result)


if __name__ == "__main__":
    main()
