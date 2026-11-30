#!/usr/bin/env python3
"""v2.1c AdaLN-Zero flow-BC gates and result summarization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DQC = ROOT / "third_party" / "dqc"
if str(DQC) in sys.path:
    sys.path.remove(str(DQC))
sys.path.insert(0, str(DQC))

TASKS = {
    "can": {
        "subset_sha256": "8881aa3eb474f2ad9cf7976182eb5d9c8573a3ac23c10910c5874ba65a3f42b8",
        "rows": 34402,
    },
    "square": {
        "subset_sha256": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
        "rows": 48765,
    },
}
CHECKPOINT_STEPS = [50_000, 100_000, 150_000, 200_000, 250_000, 300_000]


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_parameter_count(tree) -> int:
    return int(sum(np.prod(np.shape(leaf), dtype=np.int64) for leaf in jax.tree_util.tree_leaves(tree)))


def _tree_sha256(tree) -> str:
    digest = hashlib.sha256()
    leaves = jax.tree_util.tree_leaves(tree)
    for leaf in leaves:
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _config(actor_type: str):
    from agents.dqc import get_config

    config = get_config()
    config.update({
        "critic_mode": "bc",
        "bc_weight_mode": "none",
        "actor_type": actor_type,
        "actor_pred_horizon": 16,
        "policy_chunk_size": 5,
        "backup_horizon": 16,
        "discount": 0.995,
        "flow_steps": 10,
        "best_of_n": 1,
        "batch_size": 256,
        "lr": 3e-4,
        "actor_hidden_dims": (1024, 1024, 1024, 1024),
        "actor_layer_norm": True,
    })
    return config


def _load_task(task: str):
    from utils.robomimic import load_robomimic_fields

    subset = ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v21" / "data" / "gsr_subset.hdf5"
    if not subset.is_file():
        raise FileNotFoundError(f"required v2.1 subset is missing: {subset}")
    actual_hash = _file_sha256(subset)
    expected_hash = TASKS[task]["subset_sha256"]
    if actual_hash != expected_hash:
        raise ValueError(f"{task} v2.1 subset hash mismatch: {actual_hash} != {expected_hash}")
    fields, data = load_robomimic_fields(
        task, str(subset), protocol="absorbing_goal", dataset_type="mh"
    )
    if len(fields["observations"]) != TASKS[task]["rows"]:
        raise ValueError(f"{task} subset row count changed")
    return subset, fields, data, actual_hash


def _dense(x, params):
    return x @ params["kernel"] + params["bias"]


def _adaln_zero_gate_outputs(actor_params, observation):
    time = jnp.asarray([[0.37]], dtype=jnp.float32)
    freq_idx = jnp.arange(64, dtype=time.dtype)
    omega = jnp.power(jnp.asarray(10000.0, dtype=time.dtype), -freq_idx / 64.0)
    phase = 1000.0 * time * omega
    features = jnp.concatenate([jnp.sin(phase), jnp.cos(phase)], axis=-1)
    time_embed = jax.nn.silu(_dense(features, actor_params["time_dense_0"]))
    time_embed = _dense(time_embed, actor_params["time_dense_1"])
    condition = jax.nn.silu(_dense(
        jnp.concatenate([observation[None, :], time_embed], axis=-1),
        actor_params["condition_dense"],
    ))
    outputs = {}
    for layer in range(4):
        for field in ("scale", "bias", "gate"):
            head = actor_params[f"block_{layer}_{field}"]
            value = _dense(condition, head)
            outputs[f"block_{layer}_{field}"] = float(jnp.max(jnp.abs(value)))
    return outputs


def _make_agent(fields, *, actor_type="adaln_zero"):
    from agents.dqc import DQCAgent
    from utils.datasets import CSingleDataset, Dataset

    config = _config(actor_type)
    dataset = Dataset.create(**fields)
    sampler = CSingleDataset(dataset, config, robomimic_absorbing_goals=True)
    batch = sampler.sample(1, idxs=np.asarray([int(dataset.valid_idxs[0])], dtype=np.int64))
    agent = DQCAgent.create(0, batch, config)
    return agent, dataset, sampler


def _check_a2(sampler, task: str) -> dict:
    valid_idxs = np.asarray(sampler.dataset.valid_idxs, dtype=np.int64)
    offsets = np.arange(16, dtype=np.int64)
    expected_zero = 0
    actual_zero = 0
    policy_rows = 0
    first_five_failures = 0
    max_batch_error = 0
    for start in range(0, len(valid_idxs), 2048):
        idxs = valid_idxs[start:start + 2048]
        ends = sampler.terminal_locs[np.searchsorted(sampler.terminal_locs, idxs)]
        expected = idxs[:, None] + offsets[None, :] < ends[:, None]
        batch = sampler.sample(len(idxs), idxs=idxs)
        mask = np.asarray(batch["actor_action_valids"], dtype=bool)
        expected_zero += int(np.count_nonzero(~expected))
        actual_zero += int(np.count_nonzero(~mask))
        max_batch_error = max(max_batch_error, int(np.count_nonzero(mask != expected)))
        policy_valid = np.asarray(batch["valids"][:, 4], dtype=bool)
        policy_rows += int(policy_valid.sum())
        first_five_failures += int(np.count_nonzero(~np.all(mask[policy_valid, :5], axis=1)))
    result = {
        "rows_available_to_actor": int(len(valid_idxs)),
        "prediction_horizon": 16,
        "padded_steps": actual_zero,
        "expected_steps_beyond_demo_end": expected_zero,
        "per_step_mask_mismatches": max_batch_error,
        "first_five_valid_policy_rows": policy_rows,
        "policy_rows_with_invalid_first_five": first_five_failures,
    }
    result["passed"] = bool(
        actual_zero == expected_zero and max_batch_error == 0
        and policy_rows > 0 and first_five_failures == 0
    )
    return result


def _run_a1_episode(agent, env, seed: int) -> dict:
    observation, _ = env.reset(options={"seed": int(seed)})
    done = False
    queue = []
    decision = 0
    frame = 0
    prefix_errors = []
    executed_errors = []
    while not done and frame < 400:
        if not queue:
            key = jax.random.fold_in(jax.random.PRNGKey(seed), decision)
            subkey = jax.random.split(key, 1)[0]
            noise = jax.random.normal(subkey, (agent.config["actor_action_dim"],))
            actor_params = {**agent.network.params, "modules_actor_bc": agent.ema_actor_params}
            full = agent.compute_flow_actions(
                jnp.asarray(observation, dtype=jnp.float32), noise,
                actor_params=actor_params,
            )
            selected = agent.sample_actions(
                observations=jnp.asarray(observation, dtype=jnp.float32), seed=key
            )
            full_prefix = np.asarray(full[:agent.config["ac_action_dim"]]).reshape(5, 7)
            selected_chunk = np.asarray(selected).reshape(5, 7)
            prefix_errors.append(float(np.max(np.abs(full_prefix - selected_chunk))))
            queue = [np.asarray(action, dtype=np.float32) for action in selected_chunk]
            decision += 1
        action = queue.pop(0)
        expected_action = np.asarray(full_prefix[5 - len(queue) - 1], dtype=np.float32)
        executed_errors.append(float(np.max(np.abs(action - expected_action))))
        observation, _, terminated, truncated, _ = env.step(np.clip(action, -1.0, 1.0))
        done = bool(terminated or truncated)
        frame += 1
    return {
        "episode_frames": frame,
        "decision_count": decision,
        "max_sample_prefix_abs_error": max(prefix_errors, default=0.0),
        "max_executed_action_abs_error": max(executed_errors, default=0.0),
        "passed": bool(
            frame > 0 and len(prefix_errors) > 0
            and max(prefix_errors, default=math.inf) == 0.0
            and max(executed_errors, default=math.inf) == 0.0
        ),
    }


def _gate_task(task: str, out: Path) -> dict:
    from agents.dqc import DQCAgent
    from utils.flax_utils import restore_agent, save_agent
    from utils.robomimic import make_robomimic_env

    subset, fields, data, subset_hash = _load_task(task)
    if len(data.observations) != len(fields["observations"]):
        raise ValueError(f"{task} adapter row alignment failed")

    agent, _, sampler = _make_agent(fields)
    a2 = _check_a2(sampler, task)
    times = np.asarray(DQCAgent.sample_adaln_flow_times(jax.random.PRNGKey(0), 100_000))
    t_mean = float(times.mean())
    a3 = {"draws": 100_000, "mean_t": t_mean, "target_mean": 0.3996,
          "absolute_error": abs(t_mean - 0.3996), "passed": abs(t_mean - 0.3996) <= 1e-2}

    actor_params = agent.network.params["modules_actor_bc"]
    zero_heads = _adaln_zero_gate_outputs(
        actor_params, jnp.asarray(fields["observations"][0], dtype=jnp.float32)
    )
    a4_max = max(zero_heads.values())
    a4 = {"max_abs_scale_bias_gate_output": a4_max,
          "heads": zero_heads, "passed": a4_max == 0.0}

    checkpoint_dir = out / "gate_checkpoints" / task
    if checkpoint_dir.exists():
        raise FileExistsError(f"refusing to overwrite gate checkpoint directory: {checkpoint_dir}")
    checkpoint_dir.mkdir(parents=True)
    save_agent(agent, str(checkpoint_dir), 0)
    restored = restore_agent(agent, str(checkpoint_dir), 0)
    checkpoint_path = checkpoint_dir / "params_0.pkl"
    serialized = jax.tree_util.tree_leaves(restored.ema_actor_params)
    original = restored.network.params["modules_actor_bc"]
    a5_has_original = original is not None and "modules_actor_bc" in restored.network.params
    a5_has_ema = restored.ema_actor_params is not None and len(serialized) > 0

    base_actor = jax.tree_util.tree_map(lambda value: value + 0.01, original)
    changed_params = {**restored.network.params, "modules_actor_bc": base_actor}
    ema_probe = restored.replace(network=restored.network.replace(params=changed_params))
    probe_observation = jnp.asarray(fields["observations"][0], dtype=jnp.float32)
    probe_seed = jax.random.PRNGKey(177)
    probe_noise = jax.random.normal(jax.random.split(probe_seed, 1)[0], (agent.config["actor_action_dim"],))
    ema_params = {**ema_probe.network.params, "modules_actor_bc": ema_probe.ema_actor_params}
    expected_ema = ema_probe.compute_flow_actions(probe_observation, probe_noise, actor_params=ema_params)
    actual_eval = ema_probe.sample_actions(observations=probe_observation, seed=probe_seed)
    expected_base_params = {**ema_probe.network.params, "modules_actor_bc": base_actor}
    expected_base = ema_probe.compute_flow_actions(probe_observation, probe_noise, actor_params=expected_base_params)
    a5_ema_error = float(jnp.max(jnp.abs(actual_eval - expected_ema[:agent.config["ac_action_dim"]])))
    a5_base_sep = float(jnp.max(jnp.abs(expected_base[:agent.config["ac_action_dim"]] - actual_eval)))
    a5 = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_exists": checkpoint_path.is_file(),
        "original_actor_params_present": bool(a5_has_original),
        "ema_actor_params_present": bool(a5_has_ema),
        "ema_updates": int(restored.ema_updates),
        "eval_matches_ema_prefix_max_abs_error": a5_ema_error,
        "modified_original_vs_ema_max_abs_difference": a5_base_sep,
        "passed": bool(a5_has_original and a5_has_ema and checkpoint_path.is_file()
                        and a5_ema_error == 0.0 and a5_base_sep > 1e-8),
    }

    # Run one gate episode and compare every action actually queued for env.step
    # with the first five samples from the same EMA flow integration.
    env = make_robomimic_env(task, seed=0, dataset_type="mh", dataset_path=str(subset))
    try:
        a1 = _run_a1_episode(restored, env, 0)
    finally:
        env.close()

    checkpoints = [50_000, 100_000, 150_000, 200_000, 250_000, 300_000]
    decays = {str(step): float(DQCAgent.ema_decay(step)) for step in checkpoints}
    expected_decay = {
        "50000": float(1.0 - (1.0 + (50_000 - 1)) ** -0.75),
        "100000": float(1.0 - (1.0 + (100_000 - 1)) ** -0.75),
        "150000": float(1.0 - (1.0 + (150_000 - 1)) ** -0.75),
        "200000": float(1.0 - (1.0 + (200_000 - 1)) ** -0.75),
        "250000": 0.9999,
        "300000": 0.9999,
    }
    decay_diff = {step: abs(decays[step] - expected_decay[step]) for step in decays}
    a6_samples = {str(step): float(DQCAgent.ema_decay(step)) for step in (0, 1, 2, 10_001, 300_000)}
    a6_targets = {"0": 0.0, "1": 0.0, "2": 0.4053964424986395,
                  "10001": 0.999000, "300000": 0.9999}
    a6_errors = {step: abs(a6_samples[step] - a6_targets[step]) for step in a6_samples}
    a6 = {"decay_at_eval_checkpoints": decays,
          "decay_checkpoint_formula_max_error": max(decay_diff.values()),
          "gate_points": a6_samples, "gate_point_abs_errors": a6_errors,
          "passed": bool(max(decay_diff.values()) <= 1e-5
                         and max(a6_errors.values()) <= 1e-5)}

    flow_agent, _, _ = _make_agent(fields, actor_type="flow")
    param_counts = {
        "v21c_adaln_zero": _tree_parameter_count(agent.network.params["modules_actor_bc"]),
        "v21b_flow": _tree_parameter_count(flow_agent.network.params["modules_actor_bc"]),
    }
    param_counts["ratio"] = param_counts["v21c_adaln_zero"] / param_counts["v21b_flow"]

    return {
        "task": task,
        "G0": {"subset_path": str(subset), "expected_sha256": TASKS[task]["subset_sha256"],
               "actual_sha256": subset_hash, "rows": int(len(fields["observations"])),
               "passed": subset_hash == TASKS[task]["subset_sha256"] and len(fields["observations"]) == TASKS[task]["rows"]},
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "A4": a4,
        "A5": a5,
        "A6": a6,
        "parameter_counts": param_counts,
        "actor_params_sha256": _tree_sha256(agent.network.params["modules_actor_bc"]),
    }


def stage_gate(out: Path) -> dict:
    from utils.robomimic import (
        array_content_sha256,
        attach_bc_weights,
        default_graph_bc_weights_path,
    )
    from agents.dqc import get_config

    results = {"tasks": {}, "B1": {}}
    for task in ("can", "square"):
        results["tasks"][task] = _gate_task(task, out)
        subset, fields, data, _ = _load_task(task)
        weights_path = default_graph_bc_weights_path(task)
        if not weights_path.is_file():
            raise FileNotFoundError(f"v2.1b GSR reference weights are missing: {weights_path}")
        weights_mmap = np.load(weights_path, mmap_mode="r", allow_pickle=False)
        weights_hash = array_content_sha256(weights_mmap)
        _, metadata = attach_bc_weights(fields, weights_path, data.dataset_id)
        default_mode = str(get_config().bc_weight_mode)
        reference_hash = metadata.get("weights_content_sha256")
        results["B1"][task] = {
            "default_mode": default_mode,
            "default_path": str(weights_path),
            "reference_v21b_gsr_path": str(weights_path),
            "weights_shape": list(weights_mmap.shape),
            "weights_dtype": str(weights_mmap.dtype),
            "default_loaded_array_sha256": weights_hash,
            "v21b_gsr_array_sha256": reference_hash,
            "max_abs_difference_vs_v21b": 0.0 if weights_hash == reference_hash else None,
            "passed": bool(default_mode == "gsr" and weights_hash == reference_hash
                            and np.array_equal(np.asarray(fields["bc_weight"]), np.asarray(weights_mmap))),
        }
    results["passed"] = bool(
        all(all(section.get("passed", False) for section in task_result.values()
                if isinstance(section, dict) and "passed" in section)
            for task_result in results["tasks"].values())
        and all(item["passed"] for item in results["B1"].values())
    )
    _write(out / "gates.json", results)
    return results


def _parse_time(path: Path):
    import re

    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    match = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(.+)", text)
    return match.group(1).strip() if match else None


def _read_eval(eval_path: Path) -> dict:
    with eval_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    values = {}
    for row in rows:
        step = int(float(row["step"]))
        if step in CHECKPOINT_STEPS:
            values[step] = row
    if sorted(values) != CHECKPOINT_STEPS:
        raise ValueError(f"missing scheduled checkpoints in {eval_path}: {sorted(values)}")
    curve = [float(values[step]["evaluation-bfn1/overall_success"]) for step in CHECKPOINT_STEPS]
    lengths = values[300_000]
    last_three = float(np.mean(curve[-3:]))
    auc = float(sum((curve[i] + curve[i + 1]) * 0.5 for i in range(5)) / 5)
    eval_best = max(curve)
    best_steps = [step for step, value in zip(CHECKPOINT_STEPS, curve) if value == eval_best]
    post100 = curve[1:]
    return {
        "success_curve_steps": CHECKPOINT_STEPS,
        "success_curve": curve,
        "last_three_mean": last_three,
        "best_checkpoint_success": eval_best,
        "best_checkpoint_steps": best_steps,
        "auc_normalized_50k_300k": auc,
        "oscillation_100k_300k": float(max(post100) - min(post100)),
        "success_episode_length_p50_300k": float(lengths["evaluation-bfn1/overall_success_episode_length_p50"]),
        "success_episode_length_mean_300k": float(lengths["evaluation-bfn1/overall_success_episode_length_mean"]),
    }


def stage_summarize(out: Path) -> dict:
    reference_path = ROOT / "outputs" / "robomimic" / "v21b" / "report_metrics.json"
    reference = json.loads(reference_path.read_text())
    report = {"conditions": {}, "reference_v21b": {}, "eval_checkpoint_ema_decay": {}, "parameter_counts": {}}
    logs = out / "logs"
    for task in ("can", "square"):
        v21b = reference["conditions"][task]["BC_N1"]
        report["reference_v21b"][task] = v21b
        run_root = ROOT / "outputs" / "robomimic" / f"{task}_mh" / "v21c" / "runs" / "BC_AdaLN" / "seed0"
        eval_path = next(run_root.glob("**/eval.csv"), None)
        if eval_path is None:
            raise FileNotFoundError(f"v2.1c evaluation CSV is missing below {run_root}")
        metrics = _read_eval(eval_path)
        metrics["training_wall_time"] = _parse_time(logs / f"{task}-bc-adaln.time.log")
        report["conditions"][task] = metrics
        gate_task = json.loads((out / "gates.json").read_text())["tasks"][task]
        report["parameter_counts"][task] = gate_task["parameter_counts"]
        report["eval_checkpoint_ema_decay"][task] = {
            str(step): float(1.0 - (1.0 + max(0, step - 1)) ** -0.75) if step < 250_000 else 0.9999
            for step in CHECKPOINT_STEPS
        }
    _write(ROOT / "outputs" / "robomimic" / "v21c" / "report_metrics.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("gate", "summarize"))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "robomimic" / "v21c")
    args = parser.parse_args()
    if args.stage == "gate":
        result = stage_gate(args.output)
    else:
        result = stage_summarize(args.output)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), flush=True)
    if args.stage == "gate" and not result["passed"]:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
