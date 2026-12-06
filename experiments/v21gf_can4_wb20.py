#!/usr/bin/env python3
"""v2.1gf-can4 WB20 online rerun with phase hysteresis and capped radii."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments")]
OUT = ROOT / "outputs/robomimic/can_mh/v21gf_can4/wb20"
CAN_BASE = ROOT / "outputs/robomimic/can_mh"
SOURCE = CAN_BASE / "v21gf_can/wb20"
CAN2 = CAN_BASE / "v21gf_can2/wb20"
SUBSET = CAN_BASE / "v21wb/data/wb_subset.hdf5"
OFFLINE_COST = CAN_BASE / "v21wb/graph/cost_steps.npy"
EXPECTED = {
    "subset": "a0ec63d1340d1f3ce26d93c64e290b1b04e30058ec7569c94fa74e6085e9d6cd",
    "offline_cost": "f138b23acc27a21ba3ab4c1b0d4fef87ad3297914decc6276cfbbb68fa5d5824",
    "flow_100k": "be43b22d5ac1c48eb663b85895ffdef6ea2725e7c4f19abe285acb0db58d0700",
    "training_state": "bf2fdad01b2b0e3cdc724a8851d9cc38b68a8e35df6ee7acac6cf1eb8e6a8094",
    "inverse": [
        "33e33b1cf05af58c8ad46fcbbe044c73fb9c0dbc567820fa31fe25bab8353b35",
        "841cb4d16370a9011f857c580f022bf809d46c07b24f81e8917e222fddbda91a",
        "6490dc904516c018395d4c7317e2fea1934e233fb9a45b59591867921bd45b9e",
        "58e830fe5902cc9eecc86f24b0a213122c81bea593782e9a902ec1c3336fb2c2",
        "f88599444e2f69510c1771c27be26549ad2bc805d7ed3b86d8e10df829e88a68",
    ],
    "source_constants": "3901c7f144aa75d5e41d7a186ee82700d2f6ad3abc26bcf9129cfb77d41a2577",
    "source_states": "c099369dc1f87926b0e6d49fe15b702e208b412fd9438dfbcc824bcf11794bc1",
    "can2_constants": "8f9927c1a4d778803a0ccc4247e70bdc5c1af28825e15b75ef008ba86f35cb90",
    "can2_geometry": "20ed072f98fe4b7cdd5856544623ca3ffd201624cee53c0ac4e618a15fbc340c",
    "can2_local_radii": "15c49842ec72a4a860bddf17ed929aba1cb411f1542ae34b45632ea0d71c2368",
}
TAU_EXPECTED = 2.831602076483911
KAPPA_EXPECTED = 9.024902507308452
WORKERS = 10
ROUND_SEEDS = lambda r: list(range(2000 + 50 * (r - 1), 2000 + 50 * r))
PHASE_TRACKERS = {}
PHASE_CHECKS = []


def phase_sequence(gripper_cmds):
    from v21gf_phase import phase_sequence as _phase_sequence
    return _phase_sequence(gripper_cmds)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def append_jsonl(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def hash_inputs():
    paths = {
        "subset": SUBSET,
        "offline_cost": OFFLINE_COST,
        "source_flow_100k": SOURCE / "flow/ema_100000.msgpack",
        "source_training_state": SOURCE / "flow/training_state.msgpack",
        "source_constants": SOURCE / "constants.json",
        "source_states": SOURCE / "graph/states.npy",
        "can2_constants": CAN2 / "constants.json",
        "can2_geometry": CAN2 / "geometry/geometry.json",
    }
    paths.update({f"source_inverse_seed_{i}": SOURCE / f"inverse/seed_{i}.msgpack" for i in range(5)})
    paths.update({f"can2_graph_{name}": CAN2 / "graph" / name for name in (
        "states.npy", "actions.npy", "offsets.npy", "goals.npy", "success.npy", "skill.npy",
        "val_demo.npy", "demos.json", "node_rows.npy", "node_demos.npy", "local_radii.npy",
        "component_edges_upper.npy", "cost_steps_v.npy", "cost_steps.npy", "normalized.npy",
        "node_cost.npy", "neighbor_normalized.npy")})
    paths.update({f"can2_round0_label_{name}": CAN2 / "labels" / name for name in
                  ("states.npy", "indices.npy", "weights.npy", "goals.npy", "summary.json")})
    paths["can2_local_radii"] = CAN2 / "graph/local_radii.npy"
    missing = [str(path) for path in paths.values() if not path.is_file()]
    actual = {name: sha(path) for name, path in paths.items() if path.is_file()}
    expected_by_name = {
        "subset": EXPECTED["subset"], "offline_cost": EXPECTED["offline_cost"],
        "source_flow_100k": EXPECTED["flow_100k"], "source_training_state": EXPECTED["training_state"],
        "source_constants": EXPECTED["source_constants"], "source_states": EXPECTED["source_states"],
        "can2_constants": EXPECTED["can2_constants"], "can2_geometry": EXPECTED["can2_geometry"],
        "can2_local_radii": EXPECTED["can2_local_radii"],
    }
    expected_by_name.update({f"source_inverse_seed_{i}": EXPECTED["inverse"][i] for i in range(5)})
    mismatches = {name: {"expected": digest, "actual": actual.get(name)}
                  for name, digest in expected_by_name.items() if actual.get(name) != digest}
    constants = json.loads((CAN2 / "constants.json").read_text()) if (CAN2 / "constants.json").is_file() else {}
    tau, kappa = constants.get("tau_new"), constants.get("kappa_new")
    values_match = (tau is not None and kappa is not None
                    and round(float(tau), 10) == round(TAU_EXPECTED, 10)
                    and round(float(kappa), 10) == round(KAPPA_EXPECTED, 10))
    if not values_match:
        mismatches["tau_kappa_values"] = {"expected": [TAU_EXPECTED, KAPPA_EXPECTED], "actual": [tau, kappa]}
    return {"passed": not missing and not mismatches, "missing": missing, "mismatches": mismatches,
            "hashes": actual, "tau_new": tau, "kappa_new": kappa,
            "tau_match_10dp": bool(values_match), "source_can2_rounds_used": [0]}


def setup_runtime():
    """Import training/evaluation modules only in the parent process."""
    import v21gf_data as data
    import v21gf_can2_run as can2
    import v21gf_online as online
    import v21gf_learning as learning
    import v21gf_o_run as shared
    from v21gf_candidates import build_candidate_table, load_candidate_table, planner_decide, save_candidate_table

    can2.SETTINGS["wb20"]["out"] = OUT
    can2.online = online
    can2.configure("wb20")
    data.OUT = OUT
    data.ROWS = 33203
    data.TASK = "can"
    os.environ["V21GF_COLLECTION_LAYOUT"] = "can3"
    online.WORKERS = WORKERS
    online.data.Neighborhood = CandidateNeighborhood
    online.choose = choose
    online.TASK_DONE_HOOK = task_done_phase_hook
    data.phase_closed_for_rows = phase_closed_for_rows
    return data, can2, online, learning, shared, build_candidate_table, load_candidate_table, planner_decide, None, save_candidate_table


_PHASE_ARRAYS = {}


def phase_closed_for_rows(rows, offsets=None, actions=None):
    """Use one saved hysteresis sequence for each complete demo/episode."""
    import v21gf_data as data
    if data.TASK != "can":
        return None
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    offsets = data.array(data.graph_dir(0), "offsets") if offsets is None else offsets
    actions = data.array(data.graph_dir(0), "actions") if actions is None else actions
    filename = getattr(actions, "filename", None)
    key = (str(filename) if filename is not None else f"id:{id(actions)}", len(actions))
    if key not in _PHASE_ARRAYS:
        offsets_array = np.asarray(offsets, dtype=np.int64)
        (OUT / "phase").mkdir(parents=True, exist_ok=True)
        values = np.lib.format.open_memmap(OUT / "phase" / "phase_work.npy", mode="w+",
                                          dtype=np.bool_, shape=(len(actions),))
        for lo, hi in zip(offsets_array[:-1], offsets_array[1:]):
            values[int(lo):int(hi)] = phase_sequence(np.asarray(actions[int(lo):int(hi), 6], dtype=np.float64))
        values.flush()
        if filename is not None and Path(filename).parent.name == "graph":
            parent = Path(filename).parent.parent
            if parent == OUT:
                save_path = OUT / "phase/data_closed.npy"
            else:
                round_name = parent.name
                save_path = OUT / "phase" / f"{round_name}_closed.npy"
        else:
            save_path = OUT / "phase/data_closed.npy"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        temp = save_path.with_suffix(".npy.tmp")
        with temp.open("wb") as stream:
            np.save(stream, np.asarray(values), allow_pickle=False)
        temp.replace(save_path)
        del values
        (OUT / "phase/phase_work.npy").unlink(missing_ok=True)
        _PHASE_ARRAYS[key] = np.load(save_path, mmap_mode="r", allow_pickle=False)
    sequence = _PHASE_ARRAYS[key]
    return np.asarray(sequence[rows], dtype=bool)


def episodes_from_offsets(offsets):
    offsets = np.asarray(offsets, dtype=np.int64)
    lens = np.diff(offsets)
    demo = np.repeat(np.arange(len(lens), dtype=np.int64), lens)
    frame = np.arange(int(offsets[-1]), dtype=np.int64) - np.repeat(offsets[:-1], lens)
    length = np.repeat(lens, lens)
    return np.column_stack((demo, frame, length))


def current_round_constants(data, round_id):
    constants = data.read_json(OUT / "constants.json")
    return float(constants["tau_new"]), float(constants["kappa_new"])


class CandidateNeighborhood:
    def __init__(self, round_id):
        import v21gf_data as data
        from v21gf_candidates import load_candidate_table
        self.round_id = int(round_id)
        self.directory = data.graph_dir(round_id)
        self.raw = data.array(self.directory, "states")
        self.norm = data.array(self.directory, "normalized")
        self.cost = data.array(self.directory, "cost_steps_v")
        self.offsets = data.array(self.directory, "offsets")
        self.stats = {key: np.asarray(value) if isinstance(value, list) else value
                      for key, value in data.read_json(data.OUT / "constants.json").items()}
        self.new_norm = data.array(self.directory, "neighbor_normalized")
        self.table_path = data.OUT / "candidates" / f"round_{round_id}" / "table.npz"
        self.table = load_candidate_table(self.table_path)
        self.table.kappa = float(self.stats["kappa_new"])
        if len(self.new_norm) != len(self.raw) or self.table.cand_onew.shape[1] != 23:
            raise RuntimeError("candidate table or graph row dimensions differ")

    def query_new(self, observation):
        from v21gf_can2_geometry import raw_new
        raw = np.asarray(observation, dtype=np.float64)[:23]
        return ((raw_new(raw) - np.asarray(self.stats["mu_new"], dtype=np.float64))
                / np.asarray(self.stats["sigma_new"], dtype=np.float64)).astype(np.float32)

    def query(self, q_onew):
        return planner_query(np.asarray(q_onew, dtype=np.float32), self.table,
                             float(self.stats["tau_new"]), float(self.stats["kappa_new"]))

    def normalized_goals(self, state_rows, target_rows, phase_closed=None):
        import v21gf_data as data
        raw_goal = data.goal(state_rows, self.raw[np.asarray(target_rows, dtype=np.int64)],
                             phase_closed=phase_closed)
        return (raw_goal - np.asarray(self.stats["mu_z"])) / np.asarray(self.stats["sigma_z"])


def choose(neighborhood, inverse, flow, mode, observation, previous, stats, seed, decision, frame,
           previous_action=None, goal_projection=None, inverse_z_ranges=None,
           inverse_input_builder=None):
    import v21gf_data as data
    from v21gf_candidates import planner_decide
    tracker = PHASE_TRACKERS.get(int(seed))
    if frame == 0 or tracker is None:
        tracker = {"commands": [], "pending": None}
        PHASE_TRACKERS[int(seed)] = tracker
    if tracker["pending"] is not None:
        tracker["commands"].extend(float(value) for value in tracker["pending"])
        tracker["pending"] = None
    if len(tracker["commands"]) != int(frame):
        raise RuntimeError(f"phase command history length {len(tracker['commands'])} != frame {frame}")
    phase_closed = bool(phase_sequence(np.asarray(tracker["commands"] + [0.0], dtype=np.float64))[-1])
    old_phase_closed = bool(previous_action is not None and float(previous_action[6]) > 0.0)
    state_raw = data.state(observation, previous)
    state_norm = (state_raw - stats["mu_s"]) / stats["sigma_s"]
    query = neighborhood.query_new(observation)
    result = neighborhood.query(query)
    row = result.row(0)
    if mode == "1":
        target = flow(state_norm, seed, decision)[0]
        mode_name, target_row = "flow", None
        fallback = False
    else:
        mode_name, target_row = planner_decide(row, neighborhood.table)
        if goal_projection is None:
            target = neighborhood.normalized_goals(state_raw, [target_row],
                                                   phase_closed=np.asarray([phase_closed]))[0]
        else:
            raw_goal = data.goal(state_raw, neighborhood.raw[np.asarray([target_row], dtype=np.int64)],
                                 phase_closed=np.asarray([phase_closed]))[0]
            target, projection_info = goal_projection.project_raw(raw_goal, stats)
        fallback = mode_name == "return"
    if goal_projection is not None:
        if mode == "1":
            target, projection_info = goal_projection.project_normalized(target, stats)
    inverse_detail = {"mode": mode_name, "target_row": target_row}
    if inverse_input_builder is not None and mode != "1":
        candidate_row = int(target_row if mode_name == "return" else target_row - 5)
        candidate_rows = neighborhood.table.cand_index[row.idx16]
        selected = np.flatnonzero(candidate_rows == candidate_row)
        if len(selected) != 1:
            raise RuntimeError(f"selected candidate row {candidate_row} is not unique in idx16")
        distance16 = float(row.dist16[int(selected[0])])
        inverse_detail.update({"selected_candidate_row": candidate_row,
                               "selected_distance16": distance16,
                               "d_step": float(neighborhood.stats["kappa_new"] * distance16)})
    inverse_input = (np.r_[state_norm, target] if inverse_input_builder is None else
                     inverse_input_builder(state_norm, target,
                                           "planner" if mode != "1" else "flow",
                                           inverse_detail, None))
    raw_action = np.asarray(inverse(np.asarray(inverse_input, dtype=np.float32)[None])[0], dtype=np.float64)
    if inverse_input_builder is not None:
        current_sign = float(np.sign(raw_action.reshape(5, 7)[0, 6]))
        inverse_detail["previous_decision_gripper_sign_changed_by_arm"] = [
            None if previous_action is None else
            bool(np.sign(float(previous_action[6])) != current_sign)]
    inverse_info = None
    if inverse_z_ranges is not None:
        from v21gf_multihorizon import action_diagnostics
        inverse_info = action_diagnostics(target, raw_action, inverse_z_ranges, 8, 1)
        action = np.clip(raw_action, -1.0, 1.0).astype(np.float32)
    elif goal_projection is None:
        action = raw_action.astype(np.float32)
    else:
        saturation = np.abs(raw_action.reshape(5, 7)) > 1.0
        action = np.clip(raw_action, -1.0, 1.0).astype(np.float32)
    chunk = action.reshape(5, 7)
    tracker["pending"] = chunk[:, 6].astype(np.float64).copy()
    positions = row.idx16
    cand_rows = neighborhood.table.cand_index[positions]
    detail = {
        "frame": int(frame), "eligible": int(row.E_size), "velocity_ratio": 0.0,
        "target_row": target_row, "mode": mode_name,
        "n16_online_fraction": float(np.mean(neighborhood.table.cand_is_online[positions])),
        "e_online_fraction": (float(np.mean(neighborhood.table.cand_is_online[positions[row.in_E]]))
                               if row.E_size else 0.0),
        "nearest_dist": float(row.nearest_dist), "E_size": int(row.E_size),
        "fallback": bool(fallback),
        "tau": float(neighborhood.stats["tau_new"]), "kappa": float(neighborhood.stats["kappa_new"]),
        "idx16": positions.astype(np.int64).tolist(), "candidate_rows16": cand_rows.astype(np.int64).tolist(),
        "q_onew": query.astype(np.float32).tolist(),
        "phase_closed": phase_closed,
        "old_phase_closed": old_phase_closed,
        "chunk_gripper_sign_changed": bool(np.any(np.sign(chunk[1:, 6]) != np.sign(chunk[:-1, 6]))),
    }
    detail.update(inverse_detail)
    if inverse_info is not None:
        detail.update(inverse_info)
        if inverse_input_builder is None:
            query_onew = neighborhood.query_new(observation)
            detail["d_step"] = float(neighborhood.stats["kappa_new"] * np.linalg.norm(
                np.asarray(query_onew, dtype=np.float64) -
                np.asarray(neighborhood.new_norm[target_row], dtype=np.float64)))
    elif goal_projection is not None:
        detail.update(projection_info)
        detail["g_theta_saturation_by_arm"] = [float(np.mean(saturation))]
    return action, detail


def task_done_phase_hook(payload, mode, round_id, directory):
    """Persist command-stream phase diagnostics; validate the prescribed P seeds."""
    actions = np.asarray(payload["executed_actions"], dtype=np.float64)
    commands = actions[:, 6] if len(actions) else np.empty(0, dtype=np.float64)
    new_phase = phase_sequence(commands)
    old_phase = np.zeros(len(commands), dtype=bool)
    if len(commands) > 1:
        old_phase[1:] = commands[:-1] > 0.0
    seed = int(payload["seed"])
    phase_dir = directory / "phase_commands"
    phase_dir.mkdir(parents=True, exist_ok=True)
    target = phase_dir / f"{seed}.npy"
    temporary = target.with_suffix(".npy.tmp")
    with temporary.open("wb") as stream:
        np.save(stream, commands, allow_pickle=False)
    temporary.replace(target)
    details = payload.get("decisions", [])
    record = {
        "new_transition_count": int(np.count_nonzero(new_phase[1:] != new_phase[:-1])),
        "old_transition_count": int(np.count_nonzero(old_phase[1:] != old_phase[:-1])),
        "executed_commands": int(len(commands)),
        "chunk_sign_changed_fraction": float(np.mean([bool(d.get("chunk_gripper_sign_changed", False)) for d in details])) if details else None,
    }
    if mode == "planner" and round_id == 0 and 1000 <= seed <= 1004:
        mismatches = []
        for item in details:
            frame = int(item["frame"])
            actual = bool(item.get("phase_closed", False))
            expected = bool(new_phase[frame]) if frame < len(new_phase) else None
            if actual != expected:
                mismatches.append({"frame": frame, "decision_phase": actual, "phase_sequence": expected})
        record.update({"checked_decisions": len(details), "mismatches": mismatches,
                       "mismatch_count": len(mismatches)})
        PHASE_CHECKS.append({"seed": seed, **record})
    PHASE_TRACKERS.pop(seed, None)
    return record


def input_gate_and_prepare(runtime):
    data, can2 = runtime[0], runtime[1]
    result = hash_inputs()
    radii_path = CAN2 / "graph/local_radii.npy"
    radii = (np.load(radii_path, mmap_mode="r", allow_pickle=False)
             if radii_path.is_file() else np.empty((0, 0), dtype=np.float32))
    result.update({"branch": data.git("branch", "--show-current"), "head": data.git("rev-parse", "HEAD"),
                   "ancestor_99a4cb3": data.git("merge-base", "--is-ancestor", "99a4cb3", "HEAD") == "",
                   "local_radii_shape": list(radii.shape),
                   "submodules": data.git("submodule", "status").splitlines()})
    result["passed"] = (result["passed"] and result["branch"] == "v2.1oc"
                        and result["ancestor_99a4cb3"] and radii.ndim == 2
                        and radii.shape[1] == 6)
    if not result["passed"]:
        write_json(OUT / "gates/input.json", result)
        raise SystemExit("input gate failed; see gates/input.json")
    write_json(OUT / "gates/input.json", result)
    graph_out = OUT / "graph"
    graph_out.mkdir(parents=True, exist_ok=True)
    for path in sorted((CAN2 / "graph").iterdir()):
        if path.is_file():
            shutil.copy2(path, graph_out / path.name)
    for path in sorted((CAN2 / "geometry").iterdir()):
        if path.is_file():
            target = OUT / "geometry" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    labels_out = OUT / "labels"
    labels_out.mkdir(parents=True, exist_ok=True)
    for name in ("states.npy", "indices.npy", "weights.npy", "goals.npy", "summary.json"):
        shutil.copy2(CAN2 / "labels" / name, labels_out / name)
    shutil.copy2(CAN2 / "constants.json", OUT / "constants.json")
    for source, target in (
        (SOURCE / "flow/ema_100000.msgpack", OUT / "flow/ema_100000.msgpack"),
        (SOURCE / "flow/training_state.msgpack", OUT / "flow/training_state.msgpack"),
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for seed in range(5):
        target = OUT / f"inverse/seed_{seed}.msgpack"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / f"inverse/seed_{seed}.msgpack", target)
    table_result = build_round_table(runtime, 0)
    result.update({"prepare0": {"graph_files": len(list(graph_out.iterdir())),
                                "geometry_files": len(list((OUT / "geometry").iterdir()))},
                   "candidate_table": table_result})
    write_json(OUT / "gates/s0.json", result)
    return result


def phase_unit_checks(output_dir=OUT):
    cases = [
        ([-1, -1, -1], [False, False, False]),
        ([1, 1, 1, 1, 1, 1, 1], [False, True, True, True, True, True, True]),
        ([1, 1, 1, 1, 1, -1, 1, 1], [False, True, True, True, True, True, True, True]),
        ([1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1],
         [False, True, True, True, True, True, True, True, True, True, False]),
        ([0, 0], [False, False]),
    ]
    rows = []
    for commands, expected in cases:
        actual = phase_sequence(np.asarray(commands, dtype=np.float64)).tolist()
        rows.append({"commands": commands, "expected": expected, "actual": actual,
                     "passed": actual == expected})
    result = {"cases": rows, "passed": all(row["passed"] for row in rows)}
    write_json(output_dir / "gates/phase_unit.json", result)
    if not result["passed"]:
        raise RuntimeError(f"phase unit cases failed: {result}")
    return result


def phase_s0(runtime):
    import v21gf_data as data
    unit = phase_unit_checks()
    graph = data.graph_dir(0)
    states, actions = data.array(graph, "states"), data.array(graph, "actions")
    offsets = np.asarray(data.array(graph, "offsets"), dtype=np.int64)
    new_phase = phase_closed_for_rows(np.arange(len(actions), dtype=np.int64), offsets, actions)
    old_phase = np.zeros(len(actions), dtype=bool)
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo), int(hi)
        if hi - lo > 1:
            old_phase[lo+1:hi] = np.asarray(actions[lo:hi-1, 6]) > 0.0
    transitions_new, transitions_old = [], []
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        lo, hi = int(lo), int(hi)
        transitions_new.append(int(np.count_nonzero(new_phase[lo+1:hi] != new_phase[lo:hi-1])))
        transitions_old.append(int(np.count_nonzero(old_phase[lo+1:hi] != old_phase[lo:hi-1])))
    pair_rows = data.pair_rows(offsets)
    current, target = np.asarray(states[pair_rows], dtype=np.float64), np.asarray(states[pair_rows+5], dtype=np.float64)
    z_new = data.goal(current, target, phase_closed=new_phase[pair_rows])
    z_old = data.goal(current, target, phase_closed=old_phase[pair_rows])
    z_changed = np.max(np.abs(z_new-z_old), axis=1) > 1e-9
    phase_dir = OUT / "phase"
    phase_dir.mkdir(parents=True, exist_ok=True)
    np.save(phase_dir / "data_z_pair_rows.npy", pair_rows.astype(np.int64), allow_pickle=False)
    np.save(phase_dir / "data_z.npy", z_new.astype(np.float32), allow_pickle=False)
    cap_source = np.asarray(data.array(graph, "local_radii"), dtype=np.float64)
    if cap_source.ndim != 2 or cap_source.shape[1] != 6:
        raise RuntimeError(f"offline local_radii shape invalid: {cap_source.shape}")
    cap = np.percentile(cap_source, 90, axis=0).astype(np.float64)
    from experiments import v21b_local_rate_graph as old
    eps = np.asarray(old.EPS, dtype=np.float64)
    cap_check = {"shape": list(cap_source.shape), "cap": cap.tolist(), "eps": eps.tolist(),
                 "cap_ge_eps": (cap >= eps).tolist(), "passed": bool(np.all(cap >= eps))}
    np.save(phase_dir / "online_radius_cap.npy", cap, allow_pickle=False)
    write_json(OUT / "gates/radius_cap.json", cap_check)
    if not cap_check["passed"]:
        raise RuntimeError(f"offline radius cap below epsilon: {cap_check}")
    phase_stats = {
        "unit_checks": unit, "rows": int(len(actions)),
        "phase_mismatch_rows": int(np.count_nonzero(new_phase != old_phase)),
        "phase_mismatch_fraction": float(np.mean(new_phase != old_phase)),
        "transitions_new_p50_p90_max": [float(x) for x in np.percentile(transitions_new, [50, 90])]
                                        + [int(max(transitions_new, default=0))],
        "transitions_old_p50_p90_max": [float(x) for x in np.percentile(transitions_old, [50, 90])]
                                        + [int(max(transitions_old, default=0))],
        "z_pair_rows": int(len(pair_rows)), "z_changed_rows": int(np.count_nonzero(z_changed)),
        "z_changed_fraction": float(np.mean(z_changed)), "z_shape": list(z_new.shape),
        "zbar_stats_frozen": True,
    }
    write_json(OUT / "gates/phase_data.json", phase_stats)
    labels = relabel(0, runtime)
    t1 = t1_check(runtime)
    s0 = read_json(OUT / "gates/s0.json")
    s0.update({"phase": phase_stats, "radius_cap": cap_check,
               "round0_labels": labels, "T1": t1})
    write_json(OUT / "gates/s0.json", s0)
    if t1["mismatches"]:
        raise RuntimeError(f"T1 failed: {t1}")
    data.stage_result("s0", **s0)
    return s0


def build_round_table(runtime, round_id):
    data, _, _, _, _, build, _, _, _, save = runtime
    directory = data.graph_dir(round_id)
    rows = data.array(directory, "neighbor_normalized")
    offsets = data.array(directory, "offsets")
    costs = data.array(directory, "cost_steps_v")
    table = build(rows, episodes_from_offsets(offsets), costs, offline_rows=data.ROWS)
    table.kappa = float(data.read_json(OUT / "constants.json")["kappa_new"])
    path = OUT / "candidates" / f"round_{round_id}" / "table.npz"
    digest = save(table, path)
    return {"round": round_id, "rows": len(rows), "candidate_rows": len(table),
            "path": str(path), "sha256": digest}


def label_query(q_onew, table, tau, kappa):
    from v21gf_candidates import query_candidates
    return query_candidates(q_onew, table, tau, kappa)


def planner_query(q_onew, table, tau, kappa):
    from v21gf_candidates import query_candidates
    return query_candidates(q_onew, table, tau, kappa)


def t1_check(runtime):
    data = runtime[0]
    table = runtime[6](OUT / "candidates/round_0/table.npz")
    table.kappa = float(data.read_json(OUT / "constants.json")["kappa_new"])
    norm = data.array(data.graph_dir(0), "neighbor_normalized")
    selected = np.sort(np.random.default_rng(0).choice(data.ROWS, size=1000, replace=False))
    query = np.asarray(norm[selected], dtype=np.float32)
    stats = data.read_json(OUT / "constants.json")
    a = label_query(query, table, float(stats["tau_new"]), float(stats["kappa_new"]))
    b = planner_query(query, table, float(stats["tau_new"]), float(stats["kappa_new"]))
    result = {name: int(np.count_nonzero(getattr(a, name) != getattr(b, name)))
              for name in ("idx16", "in_E", "energy16")}
    result.update({"queries": 1000, "selected_rows_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
                   "mismatches": sum(result.values())})
    return result


def relabel(round_id, runtime):
    data = runtime[0]
    table = runtime[6](OUT / "candidates" / f"round_{round_id}" / "table.npz")
    stats = data.read_json(OUT / "constants.json")
    table.kappa = float(stats["kappa_new"])
    raw, norm = data.array(data.graph_dir(round_id), "states"), data.array(data.graph_dir(round_id), "normalized")
    offsets = data.array(data.graph_dir(round_id), "offsets")
    actions = data.array(data.graph_dir(round_id), "actions")
    directory = data.graph_dir(round_id).parent / "labels"
    directory.mkdir(parents=True, exist_ok=True)
    cap = len(raw) * 3
    arrays = {
        "states": np.lib.format.open_memmap(directory / "states.npy", mode="w+", dtype="float32", shape=(cap, 37)),
        "indices": np.lib.format.open_memmap(directory / "indices.npy", mode="w+", dtype="int32", shape=(cap, 16)),
        "weights": np.lib.format.open_memmap(directory / "weights.npy", mode="w+", dtype="float32", shape=(cap, 16)),
        "goals": np.lib.format.open_memmap(directory / "goals.npy", mode="w+", dtype="float32", shape=(cap, 16, 8)),
    }
    written, counts, goal_path_max = 0, [], 0.0
    for variant in range(3):
        rng = np.random.default_rng(0)
        if variant == 2:
            rng.normal(0, float(stats["sigma_p"]), size=(data.ROWS, 23))
        before = written
        for begin in range(0, len(raw), 4096):
            end = min(begin + 4096, len(raw))
            sx = np.asarray(norm[begin:end], dtype=np.float32).copy()
            raw_obs = sx[:, :23].astype(np.float64) * stats["sigma_s"][:23] + stats["mu_s"][:23]
            if variant:
                sx[:, :23] += rng.normal(0, float(stats["sigma_p"]), size=sx[:, :23].shape).astype(np.float32)
                raw_obs = sx[:, :23].astype(np.float64) * stats["sigma_s"][:23] + stats["mu_s"][:23]
            from v21gf_can2_geometry import raw_new
            q = ((raw_new(raw_obs) - stats["mu_new"]) / stats["sigma_new"]).astype(np.float32)
            result = label_query(q, table, float(stats["tau_new"]), float(stats["kappa_new"]))
            valid = result.in_E
            keep = result.E_size > 0
            if not keep.any():
                continue
            sx = sx[keep]
            valid = valid[keep]
            idx = result.idx16[keep]
            energy = result.energy16[keep]
            minimum = np.min(energy, axis=1, keepdims=True)
            weights = np.exp(-(energy - minimum))
            weights[~valid] = 0.0
            weights /= weights.sum(axis=1, keepdims=True)
            candidate_rows = table.cand_index[idx]
            successor_rows = table.cand_succ_index[idx]
            current = sx.astype(np.float64) * np.asarray(stats["sigma_s"]) + np.asarray(stats["mu_s"])
            phase = data.phase_closed_for_rows(np.arange(begin, end, dtype=np.int64), offsets, actions)[keep]
            rr, cc = np.nonzero(valid)
            goal_raw = data.goal(current[rr], raw[successor_rows[rr, cc]], phase_closed=phase[rr])
            goal_norm = ((goal_raw - np.asarray(stats["mu_z"])) / np.asarray(stats["sigma_z"])).astype(np.float32)
            goal_values = np.zeros((len(sx), 16, 8), dtype=np.float32)
            goal_values[valid] = goal_norm
            goal_path_max = max(goal_path_max, float(np.max(np.abs(goal_values[valid] - goal_norm))))
            stop = written + len(sx)
            arrays["states"][written:stop] = sx
            arrays["indices"][written:stop] = np.where(valid, candidate_rows, -1)
            arrays["weights"][written:stop] = weights.astype(np.float32)
            arrays["goals"][written:stop] = goal_values
            written = stop
        counts.append(written - before)
    for array in arrays.values():
        array.flush()
    result = {"rows": written, "counts": counts, "chunk_size": 4096,
              "goal_path_max": goal_path_max, "candidate_table_sha256": table.sha256}
    write_json(directory / "summary.json", result)
    return result


def evaluate(round_id, mode, step, name, runtime, *, collect=False, seed_start=None,
             goal_projection=None, output_dir=None, inverse_predictor_override=None,
             flow_predictor_override=None, inverse_z_ranges=None,
             inverse_input_builder=None):
    online = runtime[2]
    directory = Path(output_dir) if output_dir is not None else OUT / name
    result = online.evaluate(round_id, mode, step, directory, collect=collect,
                             collect_seed_start=seed_start, goal_projection=goal_projection,
                             inverse_predictor_override=inverse_predictor_override,
                             flow_predictor_override=flow_predictor_override,
                             inverse_z_ranges=inverse_z_ranges,
                             inverse_input_builder=inverse_input_builder)
    episodes = jsonl(directory / "episodes.jsonl")
    result["episode_diagnostics"] = runtime[1]._episode_diagnostics(directory / "episodes.jsonl")
    result["D3"] = d3_from_episodes(episodes)
    if mode == "planner":
        result["D1"] = d1_from_episodes(episodes)
    if collect:
        result["flow_sha256"] = sha(flow_path(round_id, step))
        result["collection_seeds"] = [min(row["seed"] for row in episodes), max(row["seed"] for row in episodes)]
        result["collected_env_steps"] = int(sum(row["length"] for row in episodes))
    return result


def d3_from_episodes(episodes):
    records = [row.get("phase_diagnostics", {}) for row in episodes]
    new_counts = [int(row["new_transition_count"]) for row in records if "new_transition_count" in row]
    old_counts = [int(row["old_transition_count"]) for row in records if "old_transition_count" in row]
    chunks = [float(row["chunk_sign_changed_fraction"]) for row in records
              if row.get("chunk_sign_changed_fraction") is not None]
    return {
        "episodes": len(records),
        "new_transition_count_p50_p90": np.percentile(new_counts, [50, 90]).tolist() if new_counts else [None, None],
        "old_transition_count_p50_p90": np.percentile(old_counts, [50, 90]).tolist() if old_counts else [None, None],
        "chunk_gripper_sign_changed_fraction_mean": float(np.mean(chunks)) if chunks else None,
        "per_episode": records,
    }


def flow_path(round_id, step):
    if round_id == 0:
        return OUT / "flow" / f"ema_{step}.msgpack"
    return OUT / f"r{round_id}" / "flow" / f"ema_{step}.msgpack"


def d1_from_episodes(episodes):
    decisions = [d for ep in episodes for d in ep.get("decisions", []) if d.get("mode") != "flow"]
    e_online = [d["e_online_fraction"] for d in decisions]
    return {
        "decisions": len(decisions), "E_size_ge_1_fraction": float(np.mean([d["E_size"] >= 1 for d in decisions])) if decisions else None,
        "E_size_p50": float(np.median([d["E_size"] for d in decisions])) if decisions else None,
        "graph_return_fraction": float(np.mean([d["mode"] == "return" for d in decisions])) if decisions else None,
        "nearest_dist_p50": float(np.median([d["nearest_dist"] for d in decisions])) if decisions else None,
        "idx16_online_fraction_mean": float(np.mean([d["n16_online_fraction"] for d in decisions])) if decisions else None,
        "in_E_online_fraction_mean": float(np.mean(e_online)) if e_online else 0.0,
        "tau_values": sorted({float(d["tau"]) for d in decisions}),
        "kappa_values": sorted({float(d["kappa"]) for d in decisions}),
    }


def t2_check(runtime, round_id):
    from v21gf_candidates import planner_decide
    data = runtime[0]
    path = OUT / ("eval/round_0_planner" if round_id == 0 else f"r{round_id}/eval_planner") / "episodes.jsonl"
    episodes = sorted(jsonl(path), key=lambda row: int(row["seed"]))
    chosen = []
    for episode in episodes:
        for decision in episode.get("decisions", []):
            if decision.get("mode") != "flow":
                chosen.append((episode["seed"], decision))
            if len(chosen) == 200:
                break
        if len(chosen) == 200:
            break
    if len(chosen) != 200:
        raise RuntimeError(f"T2 requires first 200 P decisions; got {len(chosen)}")
    table = runtime[6](OUT / "candidates" / f"round_{round_id}" / "table.npz")
    constants = data.read_json(OUT / "constants.json")
    table.kappa = float(constants["kappa_new"])
    idx_mismatch = mode_mismatch = target_mismatch = 0
    for _, saved in chosen:
        result = planner_query(np.asarray(saved["q_onew"], dtype=np.float32), table,
                               float(constants["tau_new"]), float(constants["kappa_new"]))
        row = result.row(0)
        idx_mismatch += int(not np.array_equal(row.idx16, np.asarray(saved["idx16"], dtype=np.int64)))
        mode, target = planner_decide(row, table)
        mode_mismatch += int(mode != saved["mode"])
        target_mismatch += int(int(target) != int(saved["target_row"]))
    return {"round": round_id, "decisions": len(chosen), "idx16_mismatches": idx_mismatch,
            "mode_mismatches": mode_mismatch, "target_row_mismatches": target_mismatch,
            "mismatches": idx_mismatch + mode_mismatch + target_mismatch}


def t3_check(episodes, round_id):
    decisions = [d for ep in episodes for d in ep.get("decisions", []) if d.get("mode") != "flow"]
    bad = sum(d["nearest_dist"] <= d["tau"] and d["mode"] == "return" for d in decisions)
    fraction = float(np.mean([d["E_size"] >= 1 for d in decisions])) if decisions else None
    return {"round": round_id, "decisions": len(decisions),
            "nearest_le_tau_return_count": int(bad), "E_size_ge_1_fraction": fraction}


def eval_p(round_id, runtime):
    data = runtime[0]
    name = "eval/round_0_planner" if round_id == 0 else f"r{round_id}/eval_planner"
    result = evaluate(round_id, "planner", None, name, runtime)
    episodes = jsonl(OUT / name / "episodes.jsonl")
    t2 = t2_check(runtime, round_id)
    t3 = t3_check(episodes, round_id)
    checks = {"T2": t2, "T3": t3}
    if round_id == 0:
        checks["phase_execution"] = verify_round0_phase(episodes, OUT / name)
    write_json(OUT / "gates" / f"T2_T3_round_{round_id}.json", checks)
    if (t2["mismatches"] or t3["nearest_le_tau_return_count"]
            or (round_id == 0 and checks["phase_execution"]["mismatches"])):
        raise RuntimeError(f"candidate consistency check failed: {checks}")
    result["T2"] = t2
    result["T3"] = t3
    result["D1"] = d1_from_episodes(episodes)
    result["D3"] = d3_from_episodes(episodes)
    data.stage_result(f"eval_{round_id}_planner", **result)
    return result


def verify_round0_phase(episodes, directory):
    checks = []
    by_seed = {int(row["seed"]): row for row in episodes}
    for seed in range(1000, 1005):
        row = by_seed.get(seed)
        action_path = directory / "phase_commands" / f"{seed}.npy"
        if row is None or not action_path.is_file():
            checks.append({"seed": seed, "missing_episode_or_actions": True, "mismatch_count": None})
            continue
        phase = phase_sequence(np.load(action_path, mmap_mode="r", allow_pickle=False))
        mismatches = []
        for decision in row.get("decisions", []):
            frame = int(decision["frame"])
            expected = bool(phase[frame]) if frame < len(phase) else None
            actual = bool(decision.get("phase_closed", False))
            if actual != expected:
                mismatches.append({"frame": frame, "decision_phase": actual, "phase_sequence": expected})
        checks.append({"seed": seed, "checked_decisions": len(row.get("decisions", [])),
                       "mismatches": mismatches, "mismatch_count": len(mismatches)})
    result = {"seeds": checks,
              "mismatches": sum(int(row["mismatch_count"] or 0) for row in checks),
              "missing": sum(bool(row.get("missing_episode_or_actions")) for row in checks)}
    result["passed"] = result["mismatches"] == 0 and result["missing"] == 0 and len(checks) == 5
    write_json(OUT / "gates/phase_execution_round0.json", result)
    return result


def collect_atomic(round_id, runtime):
    data, _, _, _, _, _, _, _, _, _ = runtime
    directory = OUT / "collect" / f"round_{round_id}"
    retry_log = OUT / "logs/collection_retries.jsonl"
    seed_list = ROUND_SEEDS(round_id)
    previous = round_id - 1
    step = 100000 + previous * 20000
    flow = flow_path(previous, step)
    retries = 0
    while True:
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        digest = sha(flow)
        pre = {"round": round_id, "flow_path": str(flow), "flow_sha256": digest,
               "seed_list": seed_list, "horizon": 400}
        write_json(directory / "meta_pre.json", pre)
        try:
            result = evaluate(previous, "1", step, f"collect/round_{round_id}", runtime,
                              collect=True, seed_start=seed_list[0])
            episodes = sorted(jsonl(directory / "episodes.jsonl"), key=lambda row: int(row["seed"]))
            actual_seeds = [int(row["seed"]) for row in episodes]
            lengths = [int(row["length"]) for row in episodes]
            post = {"round": round_id, "episodes": len(episodes), "seed_list": actual_seeds,
                    "success_count": int(sum(bool(row["success"]) for row in episodes)),
                    "env_step_sum": int(sum(lengths)), "lengths": lengths,
                    "flow_sha256_loaded": result["flow_sha256"], "retry_count_before_success": retries}
            write_json(directory / "meta_post.json", post)
            valid = (len(episodes) == 50 and actual_seeds == seed_list
                     and pre["flow_sha256"] == result["flow_sha256"] == sha(flow))
            if not valid:
                raise RuntimeError(f"collection metadata validation failed: episodes={len(episodes)}, seeds={actual_seeds}, flow_sha={result['flow_sha256']}")
            result.update({"meta_pre": pre, "meta_post": post, "retries": retries})
            data.stage_result(f"collect_{round_id}", **result)
            return result
        except Exception as exc:
            retries += 1
            append_jsonl(retry_log, {"round": round_id, "retry": retries,
                                     "reason": f"{type(exc).__name__}: {exc}",
                                     "traceback": traceback.format_exc(), "timestamp_unix": time.time()})
            if directory.exists():
                shutil.rmtree(directory)


def run_stage(stage):
    if stage == "report":
        from v21gf_can4_report import render
        return render()
    runtime = setup_runtime()
    data, can2, online, learning, shared = runtime[:5]
    if stage == "s0":
        result = input_gate_and_prepare(runtime)
        result = phase_s0(runtime)
    elif stage == "s1":
        PHASE_CHECKS.clear()
        result = eval_p(0, runtime)
    elif stage.startswith("collect_"):
        result = collect_atomic(int(stage.split("_")[1]), runtime)
    elif stage.startswith("graph_"):
        r = int(stage.split("_")[1])
        cap = np.load(OUT / "phase/online_radius_cap.npy", allow_pickle=False)
        result = can2.augment(r, online_radius_cap=cap)
        write_json(OUT / "gates" / f"radius_round_{r}.json", result.get("online_radius_cap", {}))
        if result.get("online_radius_cap", {}).get("cap_violations") != 0:
            raise RuntimeError(f"online radius cap check failed: {result.get('online_radius_cap')}")
        data.stage_result(stage, **result)
    elif stage.startswith("table_"):
        r = int(stage.split("_")[1])
        result = build_round_table(runtime, r)
        data.stage_result(stage, **result)
    elif stage.startswith("label_"):
        r = int(stage.split("_")[1])
        result = relabel(r, runtime)
        data.stage_result(stage, **result)
    elif stage.startswith("flow_"):
        r = int(stage.split("_")[1])
        result = learning.train_flow(r)
        data.stage_result(stage, **result)
    elif stage.startswith("inverse_"):
        r = int(stage.split("_")[1])
        result = shared.train_inverse(r)
        data.stage_result(stage, **result)
    elif stage.startswith("eval_flow_"):
        r = int(stage.split("_")[2])
        step = 100000 + r * 20000
        result = evaluate(r, "1", step, f"r{r}/eval_flow", runtime)
        data.stage_result(stage, **result)
    elif stage.startswith("eval_p_"):
        r = int(stage.split("_")[2])
        result = eval_p(r, runtime)
    elif stage.startswith("compare_"):
        r = int(stage.split("_")[1])
        result = shared.compare_weights(r)
        data.stage_result(stage, **result)
    else:
        raise ValueError(stage)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    args = parser.parse_args()
    started = time.perf_counter()
    result = run_stage(args.stage)
    result.setdefault("stage_seconds", time.perf_counter() - started)
    write_json(OUT / "logs" / f"{args.stage}.result.json", result)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
