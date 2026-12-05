"""Sign-invariant Can observation geometry for the v2.1gf-can2 rerun."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def quat_to_mat(q, *, return_bad=False):
    q = np.asarray(q, dtype=np.float64)
    single = q.ndim == 1
    q = np.atleast_2d(q)
    norm = np.linalg.norm(q, axis=1)
    bad = norm < 1e-8
    q = q / np.maximum(norm[:, None], 1e-300)
    x, y, z, w = q.T
    out = np.empty((len(q), 3, 3), dtype=np.float64)
    out[:, 0, 0] = 1 - 2 * (y*y + z*z)
    out[:, 0, 1] = 2 * (x*y - z*w)
    out[:, 0, 2] = 2 * (x*z + y*w)
    out[:, 1, 0] = 2 * (x*y + z*w)
    out[:, 1, 1] = 1 - 2 * (x*x + z*z)
    out[:, 1, 2] = 2 * (y*z - x*w)
    out[:, 2, 0] = 2 * (x*z - y*w)
    out[:, 2, 1] = 2 * (y*z + x*w)
    out[:, 2, 2] = 1 - 2 * (x*x + y*y)
    out[bad] = np.eye(3, dtype=np.float64)
    if single:
        out = out[0]
        bad_out = bool(bad[0])
    else:
        bad_out = bad
    return (out, bad_out) if return_bad else out


def rot6d(rotation):
    r = np.asarray(rotation, dtype=np.float64)
    return np.concatenate((r[..., :, 0], r[..., :, 1]), axis=-1)


def axis_z(rotation):
    return np.asarray(rotation, dtype=np.float64)[..., :, 2]


def raw_new(observation, *, return_bad=False):
    o = np.asarray(observation, dtype=np.float64)
    single = o.ndim == 1
    o = np.atleast_2d(o)
    re, bad_e = quat_to_mat(o[:, 3:7], return_bad=True)
    rc, bad_c = quat_to_mat(o[:, 19:23], return_bad=True)
    delta = o[:, 16:19] - o[:, 0:3]
    relative_position = np.einsum("nji,nj->ni", re, delta)
    relative_axis = np.einsum("nji,nj->ni", re, axis_z(rc))
    result = np.concatenate((o[:, 0:3], rot6d(re), o[:, 7:9], relative_position,
                             relative_axis, o[:, 16:19], axis_z(rc)), axis=1)
    if single:
        result = result[0]
        bad_result = {"eef": int(bad_e), "can": int(bad_c)}
    else:
        bad_result = {"eef": int(np.count_nonzero(bad_e)), "can": int(np.count_nonzero(bad_c))}
    return (result, bad_result) if return_bad else result


def unit_check(seed=0, count=1000):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(count, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sign_error = float(np.max(np.abs(rot6d(quat_to_mat(q)) - rot6d(quat_to_mat(-q)))))
    rc = quat_to_mat(q)
    theta = rng.uniform(-np.pi, np.pi, size=count)
    c, s = np.cos(theta), np.sin(theta)
    rz = np.zeros((count, 3, 3), dtype=np.float64)
    rz[:, 0, 0], rz[:, 0, 1] = c, -s
    rz[:, 1, 0], rz[:, 1, 1] = s, c
    rz[:, 2, 2] = 1.0
    yaw_error = float(np.max(np.abs(axis_z(rc) - axis_z(rc @ rz))))
    result = {"seed": seed, "quaternions": count,
              "rot6d_q_vs_minus_q_max_abs": sign_error,
              "axis_z_yaw_rotation_max_abs": yaw_error,
              "limit": 1e-12,
              "passed": bool(sign_error <= 1e-12 and yaw_error <= 1e-12)}
    if not result["passed"]:
        raise RuntimeError(f"Can2 observation geometry unit check failed: {result}")
    return result


def compute_dataset(states, offsets, demos_json, data_path, output_dir, dataset, env_data_path):
    """Write fixed full-data ō_new statistics and reset-to consistency records."""
    import h5py
    import v21oc_oracle_continuous_adv as oc

    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(states)
    raw_path = output_dir / "neighbor_raw.npy"
    norm_path = output_dir / "neighbor_normalized.npy"
    raw_mm = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float32, shape=(n, 23))
    sum_x = np.zeros(23, dtype=np.float64)
    sum_sq = np.zeros(23, dtype=np.float64)
    bad_e = bad_c = 0
    for start in range(0, n, 8192):
        end = min(n, start + 8192)
        values, bad = raw_new(states[start:end, :23], return_bad=True)
        raw_mm[start:end] = values.astype(np.float32)
        sum_x += values.sum(axis=0, dtype=np.float64)
        sum_sq += np.square(values, dtype=np.float64).sum(axis=0)
        bad_e += bad["eef"]
        bad_c += bad["can"]
    mean = sum_x / n
    std = np.sqrt(np.maximum(sum_sq / n - mean * mean, 0.0))
    std[std < 1e-8] = 1.0
    raw_mm.flush()
    norm_mm = np.lib.format.open_memmap(norm_path, mode="w+", dtype=np.float32, shape=(n, 23))
    for start in range(0, n, 8192):
        end = min(n, start + 8192)
        norm_mm[start:end] = ((raw_mm[start:end].astype(np.float64) - mean) / std).astype(np.float32)
    norm_mm.flush()

    demo_ids = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
    from scipy.spatial import cKDTree
    import v21gf_data as data
    tree = cKDTree(norm_mm)
    sample = np.random.default_rng(0).choice(n, size=min(5000, n), replace=False)
    tau_distances = data.cross_demo_distances(tree, norm_mm, demo_ids, sample, 16)
    tau_new = float(np.percentile(tau_distances, 90))
    pairs = data.pair_rows(offsets)
    zero_displacements = 0
    positive_inverse = []
    for start in range(0, len(pairs), 8192):
        rows = pairs[start:start+8192]
        displacement = np.linalg.norm(norm_mm[rows+5].astype(np.float64) - norm_mm[rows].astype(np.float64), axis=1)
        valid = displacement > 1e-8
        zero_displacements += int(np.count_nonzero(~valid))
        positive_inverse.extend((5.0 / displacement[valid]).tolist())
    kappa_new = float(np.percentile(np.asarray(positive_inverse, dtype=np.float64), 50))

    checks = []
    relative_sensor_rows = []
    env = oc._make_light_env()
    try:
        with h5py.File(data_path, "r") as h5:
            names = json.loads((output_dir.parent / "graph" / "demos.json").read_text())["names"]
            name_to_index = {name: i for i, name in enumerate(names)}
            selected = ("demo_50", "demo_51", "demo_52") if dataset == "wo20" else ("demo_1", "demo_3", "demo_11")
            for name in selected:
                di = name_to_index[name]
                lo, hi = int(offsets[di]), int(offsets[di+1])
                demo = h5[f"data/{name}"]
                env.reset(options={"seed": 0})
                diffs = []
                rel_pos = []
                rel_quat = []
                rel_sign = []
                for frame in range(min(50, hi-lo)):
                    observed = np.asarray(oc._reset_saved_state(env, demo["states"][frame], frame), dtype=np.float64)
                    expected_raw = np.asarray(raw_mm[lo+frame], dtype=np.float64)
                    current_raw = raw_new(observed[:23])
                    diffs.append(np.abs(current_raw - expected_raw))
                    data_obs = np.asarray(states[lo+frame, :23], dtype=np.float64)
                    rel_pos.append(np.abs(data_obs[9:12] - observed[9:12]))
                    rel_quat.append(np.abs(data_obs[12:16] - observed[12:16]))
                    rel_sign.append(min(float(np.linalg.norm(data_obs[12:16] - observed[12:16])),
                                        float(np.linalg.norm(data_obs[12:16] + observed[12:16]))))
                checks.append({"demo": name, "frames": len(diffs),
                               "raw_new_dimension_max_abs": np.max(np.asarray(diffs), axis=0).tolist()})
                relative_sensor_rows.append({"demo": name,
                    "relative_position_max_abs": np.max(np.asarray(rel_pos), axis=0).tolist(),
                    "relative_quaternion_max_abs": np.max(np.asarray(rel_quat), axis=0).tolist(),
                    "relative_quaternion_sign_invariant_max_norm": max(rel_sign)})
    finally:
        env.close()

    result = {"dataset": dataset, "rows": n, "unit_check": unit_check(),
              "mu_new": mean.tolist(), "sigma_new": std.tolist(),
              "tau_new": tau_new, "tau_sample_rows": len(sample), "kappa_new": kappa_new,
              "same_demo_pairs": len(pairs), "excluded_zero_displacement_pairs": zero_displacements,
              "quat_norm_below_1e_8_rows": {"eef": bad_e, "can": bad_c, "total": bad_e+bad_c},
              "frame_consistency": checks, "relative_sensor_reference": relative_sensor_rows,
              "files": {"neighbor_raw": str(raw_path), "neighbor_normalized": str(norm_path)}}
    (output_dir / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")
    return result

