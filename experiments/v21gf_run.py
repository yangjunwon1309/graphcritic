"""Dispatch the individual v2.1gf stages."""
import argparse
import time

import v21gf_data as data


def stage(name):
    start = time.perf_counter()
    parts = name.split("_")
    kind = parts[0]
    if name == "gate":
        return data.input_gate()
    if name == "s1":
        path_a = data.offline_data()
        graph = data.graph_build(0)
        stats = data.constants()
        result = {"path_a_max": path_a, "path_b": data.reset_check(), "path_c": data.goal_check(),
                  "constants": {key: stats[key] for key in ("tau_s", "kappa", "kappa_z", "sigma_p")},
                  "graph": graph}
    elif kind == "graph":
        round_id = int(parts[1])
        data.augmented_data(round_id)
        result = data.graph_build(round_id)
        data.normalized_data(round_id)
    elif kind == "label":
        result = data.relabel(int(parts[1]))
    elif kind in {"inverse", "flow"}:
        import v21gf_learning as learning
        train = learning.train_inverse if kind == "inverse" else learning.train_flow
        result = train(int(parts[1]))
    elif kind in {"eval", "collect"}:
        from v21gf_online import evaluate
        round_id = int(parts[1])
        if kind == "collect":
            result = evaluate(round_id-1, "1", 100_000 + (round_id-1)*20_000,
                              data.OUT / f"r{round_id}/collect", collect=True)
        else:
            mode = parts[2]
            step = int(parts[3]) if mode != "planner" else None
            directory = data.OUT / ("offline" if not round_id else f"r{round_id}") / name
            result = evaluate(round_id, mode, step, directory)
    elif kind == "report":
        from v21gf_report import report
        return report()
    else:
        raise ValueError(f"unknown stage: {name}")
    result["stage_seconds"] = time.perf_counter() - start
    return data.stage_result(name, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    stage(parser.parse_args().stage)
