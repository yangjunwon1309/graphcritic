#!/usr/bin/env python3
"""v2.1t Tool Hang PH BC checkpoint screening evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robomimic/tool_hang_ph/v21t_th"
DATA = Path.home() / ".robomimic/tool_hang/ph/low_dim_v15.hdf5"
RUN = ROOT / (
    "outputs/robomimic/tool_hang_ph/v21t/runs/BC_train_only/seed0/dqc/"
    "v21t-tool_hang-ph-bc-train-only-s0/sd00020261201_171045"
)
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
DATA_SHA = "c5cb01b119a109a3d4842ca515906e86f1f35a8ee1a333d22b3503c1a513a8f4"
CKPT_SHA = {
    50_000: "c1a266ce6ad01a5b72de4a23e8c1680249b672e5d89392564a4b14f4e10697cb",
    100_000: "0d45272527ffadcdae9b06ea2796faa2e3e5bdf708b6d4577cbe7e5d35454980",
    150_000: "66b8eeb0c031efb0a268b8c0480e918fb4cfe103efc0d7accc2498eaec35dd8e",
    200_000: "edccb100b32f6a4c86733dd09d9c6dbf670f694d297d5fdd4264d6498724a2ff",
    250_000: "7ca771e003327bd5da55120e3ea149a170ac12eccf5fb0e483bf5959ee0087a0",
    300_000: "80e2cda8c76aaf46838cec37d41bbe165bbeca46441f6bd84bdba4b7e55664b4",
}
REPOS = {
    "root": (ROOT, "quasi_develop", "395d112"),
    "qc": (ROOT / "third_party/qc", "graph-critic", "d2d6234"),
    "fql": (ROOT / "third_party/fql", "", "e8cd16e"),
    "dqc": (ROOT / "third_party/dqc", "graph-critic", "f9ba3c7"),
}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _repo_gate() -> dict:
    rows = {}
    for name, (path, branch_expected, ancestor) in REPOS.items():
        branch = git(path, "branch", "--show-current")
        head = git(path, "rev-parse", "HEAD")
        dirty = bool(git(path, "status", "--porcelain"))
        has_ancestor = subprocess.run(
            ["git", "-C", str(path), "merge-base", "--is-ancestor", ancestor, "HEAD"],
            check=False,
        ).returncode == 0
        pointer_match = True if name == "root" else (
            git(ROOT, "rev-parse", f"HEAD:third_party/{name}") == head
        )
        ok = branch == branch_expected and not dirty and has_ancestor and pointer_match
        rows[name] = {"path": str(path), "branch": branch, "head": head,
                      "required_ancestor": ancestor, "ancestor_present": has_ancestor,
                      "dirty": dirty, "root_pointer_match": pointer_match, "pass": ok}
    return {"repositories": rows, "pass": all(row["pass"] for row in rows.values())}


def _inventory() -> dict:
    flags_path = RUN / "flags.json"
    flags = json.loads(flags_path.read_text()) if flags_path.is_file() else {}
    configured_path = Path(flags.get("robomimic_dataset_path", "")).expanduser()
    data_sha = file_sha(DATA) if DATA.is_file() else None
    try:
        flags_path_ok = configured_path.resolve() == DATA.resolve()
    except OSError:
        flags_path_ok = False
    checkpoint_rows = {}
    for step, expected in CKPT_SHA.items():
        path = RUN / f"params_{step}.pkl"
        actual = file_sha(path) if path.is_file() else None
        checkpoint_rows[str(step)] = {"path": str(path), "expected_sha256": expected,
                                      "actual_sha256": actual, "pass": actual == expected}
    import h5py
    with h5py.File(DATA, "r") as source:
        demo_count = len(source["data"])
    passed = (data_sha == DATA_SHA and demo_count == 200 and flags_path_ok
              and flags.get("critic_mode") == "bc"
              and all(row["pass"] for row in checkpoint_rows.values()))
    return {"dataset_path": str(DATA), "dataset_sha256": data_sha,
            "expected_dataset_sha256": DATA_SHA, "demo_count": demo_count,
            "flags_path": str(flags_path), "flags_dataset_path": str(configured_path),
            "flags_critic_mode": flags.get("critic_mode"), "flags_pass": flags_path_ok,
            "run_dir": str(RUN), "checkpoints": checkpoint_rows, "pass": passed}


def _load_agent(step: int):
    from ml_collections import ConfigDict
    from agents import agents
    from utils.datasets import CSingleDataset, Dataset
    from utils.flax_utils import restore_agent
    from utils.robomimic import load_robomimic_fields

    flags = json.loads((RUN / "flags.json").read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = config.get("bc_weight_mode", "none")
    fields, data = load_robomimic_fields(
        "tool_hang", str(DATA), protocol="absorbing_goal", dataset_type="ph",
        cache_dir=str(OUT / "cache"),
    )
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    sample = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = agents[config["agent_name"]].create(0, sample, config)
    return restore_agent(agent, str(RUN), int(step)), data


def gate() -> dict:
    result = {"schema": "v21t_toolhang_bc_eval_gates_v1", "created_unix": time.time()}
    result["repositories"] = _repo_gate()
    inventory = _inventory()
    result["data_and_checkpoint_inventory"] = inventory
    gpu = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True, capture_output=True, check=False,
    )
    gpu_rows = [line.strip() for line in gpu.stdout.splitlines() if line.strip()]
    result["gpu_compute_processes"] = gpu_rows
    result["gpu_processes_pass"] = gpu.returncode == 0 and not gpu_rows

    env_gate = {"max_episode_length": None, "pass": False}
    b0 = {"pass": False}
    try:
        from utils.robomimic import make_robomimic_env
        env = make_robomimic_env("tool_hang", seed=0, dataset_type="ph", dataset_path=str(DATA))
        try:
            env_gate["max_episode_length"] = int(env.max_episode_length)
            env_gate["pass"] = int(env.max_episode_length) == 1000
            observation, _ = env.reset(options={"seed": 0})
            observation = np.asarray(observation, dtype=np.float32)[None, ...]
        finally:
            env.close()

        import jax
        import jax.numpy as jnp
        agent, data = _load_agent(50_000)
        obs = jnp.asarray(observation)
        seed = jax.random.PRNGKey(0)
        noise_key = jax.random.split(seed, 1)[0]
        noise = jax.random.normal(noise_key, (1, 112))
        actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
        proposal = np.asarray(agent.compute_flow_actions(obs, noise, actor_params=actor_params))
        action = np.asarray(agent.sample_actions(observations=obs, seed=seed, best_of_n_override=1))
        prefix = proposal[..., :35]
        difference = float(np.max(np.abs(prefix - action)))
        b0 = {"full_actor_output_shape": list(proposal.shape), "execution_prefix_shape": list(action.shape),
              "expected_full_shape": [1, 112], "expected_prefix_shape": [1, 35],
              "decisions": 1, "actions_per_decision": 5, "action_dim": int(data.actions.shape[-1]),
              "prefix_max_abs_difference": difference,
              "pass": proposal.shape == (1, 112) and action.shape == (1, 35)
              and int(data.actions.shape[-1]) == 7 and difference == 0.0}
    except Exception as exc:
        env_gate["error"] = f"{type(exc).__name__}: {exc}"
        b0["error"] = f"{type(exc).__name__}: {exc}"
        b0["pass"] = False
    result["environment"] = env_gate
    result["B0"] = b0
    result["passed"] = bool(result["repositories"]["pass"] and inventory["pass"]
                             and result["gpu_processes_pass"] and env_gate["pass"] and b0["pass"])
    write_json(OUT / "gates.json", result)
    if not result["passed"]:
        raise SystemExit(4)
    return result


def _eval_path(step: int) -> Path:
    return OUT / "eval/screen" / f"actor_{step:06d}_n1.json"


def _eval_matches(path: Path, step: int) -> bool:
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (value.get("task") == "tool_hang-ph" and value.get("checkpoint_step") == step
            and value.get("checkpoint_sha256") == CKPT_SHA[step]
            and value.get("dataset_sha256") == DATA_SHA and value.get("n") == 1
            and value.get("episodes") == 50 and value.get("reset_seeds") == [0, 49]
            and value.get("horizon") == 1000 and len(value.get("episode_results", [])) == 50)


def evaluate_step(step: int) -> dict:
    gates_path = OUT / "gates.json"
    if not gates_path.is_file() or not json.loads(gates_path.read_text()).get("passed"):
        raise RuntimeError("G0/B0 gate is missing or failed")
    path = _eval_path(step)
    if _eval_matches(path, step):
        return {"skipped": True, "path": str(path), "checkpoint_step": step}

    import jax
    from utils.evaluation import evaluate, flatten
    from utils.robomimic import make_robomimic_env
    agent, data = _load_agent(step)
    env = make_robomimic_env("tool_hang", seed=0, dataset_type="ph", dataset_path=str(DATA))
    horizon = int(env.max_episode_length)
    if horizon != 1000:
        env.close()
        raise RuntimeError(f"Tool Hang horizon changed after gate: {horizon}")
    try:
        np.random.seed(0)
        metrics, trajectories, _ = evaluate(
            agent=agent, agent_name="dqc", env=env, goal_conditioned=False,
            num_eval_episodes=50, num_video_episodes=0, action_dim=int(data.actions.shape[-1]),
            action_chunk_eval_size=None, best_of_n_override=1, reset_seed_start=0,
            report_success_episode_length_p50=True,
        )
    finally:
        env.close()
    episodes = []
    for index, trajectory in enumerate(trajectories):
        infos = trajectory.get("info", [])
        final_info = flatten(infos[-1]) if infos else {}
        success = float(final_info.get("success", final_info.get("episode.success", 0.0))) > 0.0
        episodes.append({"episode_index": index, "seed": index, "success": success,
                         "length": int(len(trajectory.get("action", [])))})
    success_rate = float(np.mean([row["success"] for row in episodes]))
    if len(episodes) != 50 or not np.isclose(success_rate, float(metrics.get("success", 0.0)), atol=1e-12):
        raise RuntimeError("episode result records do not match aggregate success")
    value = {
        "schema": "v21t_toolhang_bc_eval_screen_v1", "task": "tool_hang-ph",
        "dataset_path": str(DATA), "dataset_sha256": DATA_SHA, "run_dir": str(RUN),
        "checkpoint_step": step, "checkpoint_path": str(RUN / f"params_{step}.pkl"),
        "checkpoint_sha256": CKPT_SHA[step], "critic_mode": "bc", "actor_source": "EMA",
        "n": 1, "actions_per_decision": 5, "action_dim": int(data.actions.shape[-1]),
        "horizon": horizon, "episodes": 50, "reset_seeds": [0, 49],
        "success_rate": success_rate,
        "success_episode_length_p50": metrics.get("success_episode_length_p50"),
        "success_episode_length_mean": metrics.get("success_episode_length_mean"),
        "failed_episodes": sum(not row["success"] for row in episodes),
        "episode_results": episodes,
    }
    write_json(path, value)
    return value


def summarize() -> dict:
    if not json.loads((OUT / "gates.json").read_text()).get("passed"):
        raise RuntimeError("G0/B0 gate is missing or failed")
    rows = []
    for step in STEPS:
        path = _eval_path(step)
        if not _eval_matches(path, step):
            raise RuntimeError(f"missing or mismatched result: {path}")
        value = json.loads(path.read_text())
        rows.append({"step": step, "success_rate": value["success_rate"],
                     "success_percent": 100.0 * value["success_rate"],
                     "success_episode_length_p50": value["success_episode_length_p50"],
                     "success_episode_length_mean": value["success_episode_length_mean"],
                     "failed_episodes": value["failed_episodes"], "episodes": 50,
                     "path": str(path)})

    def average(selected):
        return {"checkpoint_count": len(selected),
                "mean_success_percent": float(np.mean([row["success_percent"] for row in selected])),
                "mean_success_length_p50": float(np.mean([row["success_episode_length_p50"] for row in selected])),
                "mean_failed_episodes": float(np.mean([row["failed_episodes"] for row in selected]))}

    ranked = sorted(rows, key=lambda row: (row["success_rate"], row["step"]), reverse=True)
    result = {"schema": "v21t_toolhang_bc_eval_summary_v1", "evaluations": rows,
              "mean_all_six": average(rows),
              "mean_100k_to_300k": average([row for row in rows if row["step"] >= 100_000]),
              "highest": ranked[0], "top3": ranked[:3]}
    write_json(OUT / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("gate", "eval", "summary"))
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "gate":
        gate()
    elif args.stage == "eval":
        if args.step not in STEPS:
            parser.error("eval requires a scheduled --step")
        evaluate_step(args.step)
    else:
        summarize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
