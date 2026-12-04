"""One element at a time planner diagnostics for Square WO50."""
from __future__ import annotations

import argparse
import json
import pickle
import re

import h5py
import numpy as np
from scipy.spatial import cKDTree

import v21gf_data as gf
import v21ig_online as ig
import v21iq_inverse as iq
import v21oc_oracle_continuous_adv as oc

OUT = gf.OUT.with_name("v21gf_d")
GRAPH = gf.graph_dir(0)
OBS23 = iq.OLD / "cache/normalized_obs.npy"
IG_GATE = ig.OUT / "input_gate_tau.json"
OLD_COST = iq.GRAPH / "cost_steps.npy"
REPORTS = gf.ROOT / "docs/reports"
STATES = ("ee_pos", "ee_quat", "gripper_qpos", "nut_to_ee_pos", "nut_to_ee_quat",
          "nut_pos", "nut_quat", "ee_linear", "ee_angular", "gripper_delta", "nut_linear", "nut_angular")
BLOCKS = ("xyz", "xyzw", "01", "xyz", "xyzw", "xyz", "xyzw", "xyz", "xyz", "01", "xyz", "xyz")
QUATS = {"EE": slice(3, 7), "nut→EEF": slice(12, 16), "nut": slice(19, 23)}
VARIANTS = {"D0": (), "D1": ("G",), "D2": ("K",), "D3": ("κ",), "D4": ("F",),
            "D5": ("I",), "D6": ("G", "K", "κ", "F", "I"), "D7": ("G", "K")}
WORKERS = 10
SEEDS = set(range(1000, 1050))


def emit(stage, record):
    gf.write_json(OUT / "logs" / f"{stage}.result.json", record)
    print(json.dumps(record, sort_keys=True), flush=True)


def params_expected(report, gf_table):
    hashes = {}
    for line in report.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not (cells[0].isdigit() and re.fullmatch("[0-9a-f]{64}", cells[-1].strip("`"))):
            continue
        if gf_table:
            if cells[0] != "0" or len(cells) != 6:
                continue
            seed = int(cells[1])
        else:
            if len(cells) != 6:
                continue
            seed = int(cells[0])
        hashes[seed] = cells[-1].strip("`")
    return hashes


def input_gate():
    paths = [iq.DATA, OLD_COST, OBS23, iq.META_PATH, IG_GATE, gf.OUT / "constants.json",
             GRAPH / "cost_steps_v.npy", GRAPH / "normalized.npy", GRAPH / "states.npy",
             GRAPH / "offsets.npy", GRAPH / "demos.json", iq.OUT / "input_gate.json",
             iq.OUT / "prepared/extra_standardization.json", REPORTS / "v2.1gf_graph_flow.md",
             REPORTS / "v2.1iq_inverse.md", oc.RUN / "flags.json", iq.GRAPH / "graph_targets.npz",
             iq.GRAPH / "gsr_retrieval_weights.npy"]
    expected = {iq.DATA: iq.SUBSET_SHA, OLD_COST: iq.COST_SHA, iq.META_PATH: iq.META_SHA,
                oc.RUN / "params_100000.pkl": oc.ACTOR_SHA[100000],
                oc.RUN / "params_300000.pkl": oc.ACTOR_SHA[300000]}
    errors = []
    for report_name, is_gf in (("v2.1gf_graph_flow.md", True), ("v2.1iq_inverse.md", False)):
        report = REPORTS / report_name
        stated = params_expected(report, is_gf) if report.is_file() else {}
        for seed in range(5):
            path = (gf.OUT / "inverse" / f"seed_{seed}.msgpack" if is_gf else
                    iq.OUT / "training" / f"seed_{seed}" / "best_params.msgpack")
            paths.append(path)
            if not is_gf:
                paths.append(path.with_name("result.json"))
            if seed in stated:
                expected[path] = stated[seed]
            else:
                errors.append(f"SHA-256 absent for seed {seed} in {report}")
    if iq.META_PATH.is_file():
        metadata = gf.read_json(iq.META_PATH)
        for path in metadata["files"].values():
            try:
                paths.append(iq._local_path(path))
            except FileNotFoundError:
                errors.append(f"missing {path}")
    hashes = {}
    for path in sorted(set(paths) | expected.keys()):
        if not path.is_file():
            errors.append(f"missing {path}")
        elif path in expected:
            digest = iq._sha(path)
            hashes[str(path.relative_to(gf.ROOT))] = digest
            if digest != expected[path]:
                errors.append(f"{path}: expected {expected[path]}, got {digest}")
    record = {"errors": errors, "hashes": hashes, "head": gf.git("rev-parse", "HEAD"),
              "origin": gf.git("rev-parse", "origin/v2.1oc"), "ancestor": gf.git("rev-parse", "b4b1776"),
              "submodules": gf.git("submodule", "status").splitlines()}
    if not errors:
        constants = gf.read_json(gf.OUT / "constants.json")
        for key, value in (("kappa", 2.5047008343731), ("tau_s", 4.5452500446683)):
            if not np.isclose(constants[key], value, rtol=0, atol=5e-13):
                errors.append(f"v2.1gf {key}: expected {value}, got {constants[key]}")
        for path, shape in ((OBS23,(gf.ROWS,23)), (GRAPH/"states.npy",(gf.ROWS,37)),
                            (GRAPH/"normalized.npy",(gf.ROWS,37)), (OLD_COST,(gf.ROWS,)),
                            (GRAPH/"cost_steps_v.npy",(gf.ROWS,))):
            if gf.load(path).shape != shape:
                errors.append(f"{path}: shape {gf.load(path).shape}, expected {shape}")
        with (oc.RUN / "params_300000.pkl").open("rb") as handle:
            params = pickle.load(handle)["agent"]["network"]["params"]["modules_action_critic"]
        critic_tree = oc._tree_sha256(params)
        record["critic_tree_sha256"] = critic_tree
        if critic_tree != iq.CRITIC_TREE_SHA:
            errors.append(f"critic tree: expected {iq.CRITIC_TREE_SHA}, got {critic_tree}")
    emit("gate", {**record, "passed": not errors})
    if errors:
        raise SystemExit(2)


def path_check():
    reference = gf.array(GRAPH, "states")
    offsets = gf.array(GRAPH, "offsets")
    demos = gf.read_json(GRAPH / "demos.json")["names"]
    per_demo = {}
    env = oc._make_light_env()
    try:
        with h5py.File(iq.DATA, "r") as source:
            for name in ("demo_50", "demo_51", "demo_52"):
                lo = int(offsets[demos.index(name)])
                env.reset(options={"seed": 0})
                observations = [oc._reset_saved_state(env, sim, step)
                                for step, sim in enumerate(source[f"data/{name}/states"][:50])]
                raw = gf.trajectory_states(np.asarray(observations))
                hdf = reference[lo:lo+len(raw)]
                errors = np.abs(raw-hdf)
                max_frame, max_dim = np.unravel_index(np.argmax(errors), errors.shape)
                per_demo[name] = {"maxima": errors.max(axis=0).tolist(), "argmax_frame": int(max_frame),
                                  "argmax_dimension": int(max_dim), "values": [float(raw[max_frame,max_dim]),
                                  float(hdf[max_frame,max_dim])],
                                  "quat_sign_invariant_l2": {
                                      label: float(np.minimum(np.linalg.norm(raw[:, q]-hdf[:, q], axis=1),
                                                              np.linalg.norm(raw[:, q]+hdf[:, q], axis=1)).max())
                                      for label, q in QUATS.items()}}
    finally:
        env.close()
    normalized23 = gf.load(OBS23)
    starts = gf.pair_rows(offsets)
    distance = np.linalg.norm(normalized23[starts+5] - normalized23[starts], axis=1)
    with np.errstate(divide="ignore"):
        kappa = float(np.median(5.0 / distance))
    emit("path", {"per_demo": per_demo,
                  "w_negative": {label: int(np.count_nonzero(reference[:, q.stop-1] < 0))
                                 for label, q in QUATS.items()},
                  "rows": len(reference), "kappa23": kappa,
                  "tau23": gf.read_json(IG_GATE)["tau_s"]["value"],
                  "zero_distance_pairs": int(np.count_nonzero(distance == 0))})


def fallback_agent(offsets):
    from utils.robomimic import attach_bc_weights, attach_graph_targets, load_robomimic_fields

    # Any cache materialization belongs to this experiment.
    fields, dataset = load_robomimic_fields("square", str(iq.DATA), protocol="absorbing_goal",
        dataset_type="mh", cache_dir=str(OUT / "cache/robomimic"))
    attach_graph_targets(fields, iq.GRAPH / "graph_targets.npz", dataset.dataset_id, horizon=5, gamma=0.995)
    attach_bc_weights(fields, iq.GRAPH / "gsr_retrieval_weights.npy", dataset.dataset_id)
    context = oc._make_template(oc._load_flags(), fields)
    actor = oc._load_agent(context, 100000)
    return actor, oc._support_context(offsets)


class Planner:
    def __init__(self, variant):
        switches = VARIANTS[variant]
        data = gf.read_json(OUT / "logs/path.result.json")
        self.neighbors23 = "K" in switches
        self.inverse_iq = "I" in switches
        self.use_fallback = "F" in switches
        self.name = variant
        self.raw = gf.array(GRAPH, "states")
        self.stats = {key: np.asarray(value) if isinstance(value, list) else value
                      for key, value in gf.read_json(gf.OUT / "constants.json").items()}
        offsets = gf.array(GRAPH, "offsets")
        self.sources = gf.pair_rows(offsets)
        normalized37 = gf.array(GRAPH, "normalized")
        self.norm23 = gf.load(OBS23) if self.neighbors23 or self.inverse_iq else None
        self.tree = cKDTree((self.norm23 if self.neighbors23 else normalized37)[self.sources])
        self.costs = gf.load(OLD_COST) if "G" in switches else gf.array(GRAPH, "cost_steps_v")
        self.tau = data["tau23"] if self.neighbors23 else self.stats["tau_s"]
        self.kappa = 0. if "κ" in switches else (data["kappa23"] if self.neighbors23 else self.stats["kappa"])
        self.history = {}
        if self.neighbors23 or self.inverse_iq:
            meta = gf.read_json(iq.META_PATH)
            self.mean = np.asarray(meta["observation_mean"], dtype=np.float64)
            self.std = np.asarray(meta["observation_std"], dtype=np.float64)
        if self.inverse_iq:
            model, params, _ = iq._load_theta()
            extra = gf.read_json(iq.OUT / "prepared/extra_standardization.json")
            self.iq_runtime = {"mean": self.mean, "std": self.std, "model": model,
                               "theta_params": params, "extra_mean": np.asarray(extra["mean"]),
                               "extra_std": np.asarray(extra["std"])}
        else:
            from v21gf_learning import inverse_predictor
            self.inverse = inverse_predictor(0)
        if self.use_fallback:
            self.actor, self.support = fallback_agent(offsets)

    def action(self, obs, previous_step, seed, decision, frame):
        raw = gf.state(obs, previous_step)
        norm = (raw - self.stats["mu_s"]) / self.stats["sigma_s"]
        obs32 = np.asarray(obs, dtype=np.float32)
        if self.neighbors23 or self.inverse_iq:
            x = (obs32.astype(np.float64) - self.mean) / self.std
        else:
            x = None
        dist, index = self.tree.query(x if self.neighbors23 else norm, k=16, workers=1)
        rows = self.sources[index]
        energy = 5.0 + self.costs[rows+5].astype(np.float64) + self.kappa * dist
        eligible = (dist <= self.tau) & np.isfinite(energy)
        h, previous_x, proposal = self.history.get(seed, (np.zeros(35, dtype=np.float32), None, None))
        old_stage = None
        if eligible.any():
            positions = np.flatnonzero(eligible)
            order = np.lexsort((rows[positions], dist[positions], energy[positions]))
            target = int(rows[positions[order[0]]] + 5)
            mode = "inverse"
        elif self.use_fallback:
            mode = "fallback"
            target = None
        else:
            recover = self.kappa * dist + self.costs[rows]
            target = int(rows[np.lexsort((rows, dist, recover))[0]])
            mode = "recovery"

        if mode == "fallback":
            action, _, detail = oc._candidate_record(self.actor, obs32, seed, decision, self.name,
                                                      self.support, proposal, continuous=False, project=True)
            proposal = detail["proposals"][detail["selected_index"]].copy()
            old_stage = detail["stage"]
        elif self.inverse_iq:
            v = np.zeros(23) if previous_x is None else x - previous_x
            self.iq_runtime["current_h"] = h
            action, _ = ig._goal_at_state(x, self.norm23[target], v, self.iq_runtime)
            proposal = None
        else:
            z = (gf.goal(raw, self.raw[target])[0] - self.stats["mu_z"]) / self.stats["sigma_z"]
            action = self.inverse(np.r_[norm, z][None])[0]
            proposal = None

        action = np.clip(np.asarray(action, dtype=np.float32).reshape(35), -1, 1)
        self.history[seed] = (action.copy(), x, proposal)
        return action, {"frame": frame, "eligible": int(eligible.sum()), "mode": mode,
                        "target_row": target, "fallback_stage": old_stage}


def evaluate(variant):
    directory = OUT / variant
    path = directory / "episodes.jsonl"
    completed = oc._jsonl_read(path)
    missing = SEEDS.difference(row["seed"] for row in completed)
    pending = len(missing)
    planner = Planner(variant)
    if pending:
        pool = oc.WorkerPool(WORKERS)
        try:
            for seed in sorted(missing):
                pool.tasks.put({"kind": "eval", "eval_id": variant, "seed": seed,
                                "capture_trajectory": True, "raw_observation": True, "max_frames": 400})
            while pending:
                message = pool.messages.get(timeout=180)
                kind, worker, payload = message[:3]
                if kind == "action_request":
                    _, _, req, _, seed, decision, frame, obs, previous = message
                    try:
                        action, detail = planner.action(obs, previous, seed, decision, frame)
                        pool.replies[worker].put((req, "ok", action, detail))
                    except Exception as exc:
                        pool.replies[worker].put((req, "error", str(exc)))
                        raise
                elif kind == "task_done":
                    row = {key: payload[key] for key in ("seed", "success", "length", "decisions")}
                    oc._jsonl_append(path, row)
                    completed.append(row)
                    planner.history.pop(row["seed"], None)
                    pending -= 1
                    print(f"{variant} {len(completed)}/50 episodes", flush=True)
                elif kind in ("worker_error", "task_error"):
                    raise RuntimeError(payload)
        finally:
            pool.close()

    import jax
    if len(completed) != 50 or {r["seed"] for r in completed} != SEEDS:
        raise RuntimeError("incomplete episode list")
    lengths = [r["length"] for r in completed if r["success"]]
    decisions = [record for r in completed for record in r["decisions"]]
    counts = {mode: sum(r["mode"] == mode for r in decisions) for mode in ("inverse", "recovery", "fallback")}
    record = {"episodes": len(completed), "new_episodes": len(missing), "successes": len(lengths),
              "success_length_p50": float(np.median(lengths)) if lengths else None,
              "decisions": len(decisions), "modes": counts, "empty": sum(not r["eligible"] for r in decisions),
              "eligible_p50": float(np.median([r["eligible"] for r in decisions])),
              "workers": WORKERS, "devices": [str(d) for d in jax.devices()]}
    gf.write_json(directory / "summary.json", record)
    emit(variant, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "path", "report", *VARIANTS))
    stage = parser.parse_args().stage
    if stage == "gate":
        input_gate()
    elif stage == "path":
        path_check()
    elif stage == "report":
        from v21gf_d_report import report
        report()
    else:
        evaluate(stage)
