#!/usr/bin/env python3
"""Run a fixed 10-update C0 comparison using one DQC source tree."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dqc-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--flags", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--batch-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--modified", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()

    root = args.source_dqc_root.resolve()
    project_root = args.project_root.resolve()
    sys.path[:0] = [str(root), str(project_root / "third_party/qc"),
                    str(project_root / "third_party/fql")]
    import flax
    import jax
    import numpy as np
    from ml_collections import ConfigDict
    from agents import agents
    from agents.dqc import DQCAgent, actor_warmup_cosine_lr

    flags = json.loads(args.flags.read_text())
    config = ConfigDict(flags["agent"])
    config.critic_mode = flags["critic_mode"]
    config["bc_weight_mode"] = flags["agent"].get("bc_weight_mode", "none")
    if args.modified:
        config.critic_lr_schedule = "constant"
        config.critic_ema = False
    with np.load(args.batch, allow_pickle=False) as source:
        batch = {key: jax.device_put(np.asarray(source[key])) for key in source.files}
    for key in json.loads(args.batch_manifest.read_text()).get("none_keys", []):
        batch[key] = None
    agent = agents[config["agent_name"]].create(args.seed, batch, config)
    losses = []
    for _ in range(args.updates):
        agent, info = agent.update(batch)
        jax.block_until_ready(info)
        losses.append(float(np.asarray(jax.device_get(info["action_critic/critic_loss"]))))
    leaves = jax.tree_util.tree_leaves(agent.network.params)
    actor_ema_leaves = jax.tree_util.tree_leaves(agent.ema_actor_params)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saved = {f"network_leaf_{index:04d}": np.asarray(jax.device_get(leaf))
             for index, leaf in enumerate(leaves)}
    module_leaf_counts = {}
    for module_name in ("modules_actor_bc", "modules_action_critic",
                        "modules_target_action_critic", "modules_value"):
        module_leaves = jax.tree_util.tree_leaves(agent.network.params[module_name])
        module_leaf_counts[module_name] = len(module_leaves)
        saved.update({f"{module_name}_leaf_{index:04d}": np.asarray(jax.device_get(leaf))
                      for index, leaf in enumerate(module_leaves)})
    saved.update({f"actor_ema_leaf_{index:04d}": np.asarray(jax.device_get(leaf))
                  for index, leaf in enumerate(actor_ema_leaves)})
    np.savez(args.output, **saved)
    lr_rows = []
    for step in (0, 500, 150_000, 300_000):
        actor_lr = float(np.asarray(actor_warmup_cosine_lr(step, peak_lr=float(config["lr"]))))
        critic_lr = float(np.asarray(actor_warmup_cosine_lr(step, peak_lr=float(config["lr"]))))
        lr_rows.append({"step": step, "actor": actor_lr, "critic": critic_lr})
    ema_rows = []
    for step in (0, 1, 2, 10_001, 300_000):
        value = float(np.asarray(DQCAgent.ema_decay(step)))
        ema_rows.append({"n": step, "actor": value, "critic": value})
    record = {
        "source_dqc_root": str(root), "seed": args.seed, "updates": args.updates,
        "modified_flags_explicitly_disabled": bool(args.modified),
        "losses": losses, "parameter_leaf_count": len(leaves),
        "module_leaf_counts": module_leaf_counts,
        "actor_ema_leaf_count": len(actor_ema_leaves),
        "lr_schedule": lr_rows, "ema_decay": ema_rows,
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
