#!/usr/bin/env python3
"""SIM-side data generation and evaluation for DIRECT v2.1img."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(os.environ.get("GRAPHCRITIC_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = Path(os.environ.get("V21IMG_ROOT", ROOT / "outputs/robomimic/v21img")).resolve()
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "third_party/dqc"),
                str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql")]
SOURCE = {"sqwo": ROOT / "outputs/robomimic/square_mh/v21gf_o",
          "sqwb": ROOT / "outputs/robomimic/square_mh/v21gf_wb"}
SUBSET = {"sqwo": ROOT / "outputs/robomimic/square_mh/v21/data/gsr_subset.hdf5",
          "sqwb": ROOT / "outputs/robomimic/square_mh/v21wb/data/wb_subset.hdf5"}
EXPECTED_ROWS = {"sqwo": 48765, "sqwb": 44676}
EXPECTED_SUBSET_SHA = {
    "sqwo": "52be627d2294b28e8137a4d2996db83b0b51164a690b0971bc4647b26bffd515",
    "sqwb": "0698b340e057f8df6f1fbd5fc87486f9da44bc9ba86bfa0347055a9806f5065b",
}
EMB_DEFAULT = Path("/home/yjw/BOOST/boost/perception/object_pose_graph/.pixi/envs/emb/bin/python")
LEARN_DEFAULT = ROOT / "experiments/v21img_learn.py"
CAMERAS = ("agentview", "robot0_eye_in_hand")
SEEDS = tuple(range(1000, 1050))
HORIZON = 400
_RPC = None


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _write_npy(path: Path, value) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def _marker(root: Path, stage: str, inputs: list[Path], config: dict,
            outputs: list[Path]) -> dict | None:
    marker = root / f"{stage}.done.json"
    if not marker.is_file():
        existing = [str(p) for p in outputs if p.exists()]
        if existing:
            raise RuntimeError(f"incomplete {stage} outputs exist; refusing overwrite: {existing[:8]}")
        return None
    record = _json(marker)
    input_hashes = {}
    for path in inputs:
        if path.is_file():
            input_hashes[str(path)] = _sha(path)
            continue
        cleanup_summary = path.parent / "cleanup_summary.json"
        archived_sha = None
        if path.name == "tokens.npy" and cleanup_summary.is_file():
            archived_sha = _json(cleanup_summary).get("token_sha256_before_delete")
        saved_sha = record.get("inputs_sha256", {}).get(str(path))
        if archived_sha is None or archived_sha != saved_sha:
            raise RuntimeError(f"completed {stage} input missing or hash mismatch: {path}")
        input_hashes[str(path)] = saved_sha
    if record.get("inputs_sha256") != input_hashes or record.get("config") != config:
        raise RuntimeError(f"completed {stage} input/config differs: {marker}")
    for path in outputs:
        saved_sha = record.get("outputs_sha256", {}).get(str(path))
        if not path.is_file() and path.name == "tokens.npy":
            cleanup_summary = path.parent / "cleanup_summary.json"
            if cleanup_summary.is_file() and _json(cleanup_summary).get("token_sha256_before_delete") == saved_sha:
                continue
        if not path.is_file() or saved_sha != _sha(path):
            raise RuntimeError(f"completed {stage} output missing or hash mismatch: {path}")
    print(f"{stage} skipped: done marker and output hashes verified", flush=True)
    return record


def _finish(root: Path, stage: str, inputs: list[Path], config: dict,
            outputs: list[Path], summary: dict, started: float) -> dict:
    marker = {"stage": stage, "inputs_sha256": {str(p): _sha(p) for p in inputs},
              "config": config, "outputs_sha256": {str(p): _sha(p) for p in outputs},
              "summary": summary, "wall_time_s": time.perf_counter() - started}
    _write_json(root / f"{stage}.done.json", marker)
    print(json.dumps({"stage": stage, "status": "complete", "summary": summary,
                      "wall_time_s": marker["wall_time_s"]}, sort_keys=True), flush=True)
    return marker


def _input_paths(task: str) -> list[Path]:
    src = SOURCE[task]
    graph = src / "graph"
    return [SUBSET[task], src / "constants.json", graph / "states.npy",
            *(graph / f"{n}.npy" for n in ("actions", "offsets", "val_demo"))]


def _load_source(task: str):
    import numpy as np
    graph = SOURCE[task] / "graph"
    states = np.load(graph / "states.npy", mmap_mode="r", allow_pickle=False)
    actions = np.load(graph / "actions.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.asarray(np.load(graph / "offsets.npy", mmap_mode="r", allow_pickle=False), dtype=np.int64)
    val_demo = np.asarray(np.load(graph / "val_demo.npy", mmap_mode="r", allow_pickle=False), dtype=bool)
    return states, actions, offsets, val_demo, _json(SOURCE[task] / "constants.json")


def _env(task: str, *, offscreen: bool):
    import h5py
    import json as json_module
    import robosuite
    import v21oc_oracle_continuous_adv as oc
    os.environ["V21GF_CAN_DATA_PATH"] = str(SUBSET[task])
    with h5py.File(SUBSET[task], "r") as h5:
        metadata = json_module.loads(h5["data"].attrs["env_args"])
    kwargs = dict(metadata["env_kwargs"])
    kwargs["has_renderer"] = False
    kwargs["has_offscreen_renderer"] = bool(offscreen)
    kwargs["use_camera_obs"] = False
    raw = robosuite.make(metadata["env_name"], **kwargs)
    return oc._LightRobomimicWrapper(raw)


def render_pair(raw) -> "object":
    import numpy as np
    frames = [raw.sim.render(width=224, height=224, camera_name=name)[::-1]
              for name in CAMERAS]
    result = np.stack(frames).astype(np.uint8, copy=False)
    if result.shape != (2, 224, 224, 3):
        raise RuntimeError(f"render_pair shape mismatch: {result.shape}")
    return result


def proprio(raw) -> "object":
    import numpy as np
    from scipy.spatial.transform import Rotation
    obs = raw._get_observations(force_update=True)
    q = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
    qvel = np.asarray(obs["robot0_gripper_qvel"], dtype=np.float64).reshape(-1)
    w = float(q[0] - q[1])
    wdot = float(qvel[0] - qvel[1])
    rotation = Rotation.from_quat(np.asarray(obs["robot0_eef_quat"], dtype=np.float64)).as_matrix()
    value = np.concatenate((np.asarray(obs["robot0_joint_pos"], dtype=np.float32).reshape(7),
        np.asarray(obs["robot0_joint_vel"], dtype=np.float32).reshape(7), np.asarray([w, wdot], np.float32),
        np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3),
        rotation[:, :2].astype(np.float32).reshape(6)))
    if value.shape != (25,) or not np.isfinite(value).all():
        raise RuntimeError(f"invalid proprio: {value.shape}")
    return value


def _rpc_send(conn, header: dict, arrays=()) -> None:
    import numpy as np
    normalized = [np.ascontiguousarray(x) for x in arrays]
    header = {**header, "arrays": [{"dtype": x.dtype.str, "shape": list(x.shape)} for x in normalized]}
    conn.send_bytes(json.dumps(header, separators=(",", ":"), allow_nan=False).encode())
    for value in normalized:
        conn.send_bytes(memoryview(value).cast("B"))


def _rpc_recv(conn):
    import numpy as np
    header = json.loads(conn.recv_bytes().decode("utf-8"))
    values = []
    for item in header.get("arrays", []):
        raw = conn.recv_bytes()
        values.append(np.frombuffer(raw, dtype=np.dtype(item["dtype"])).reshape(item["shape"]).copy())
    if not header.get("ok", True):
        raise RuntimeError(f"EMB RPC {header.get('error_type')}: {header.get('error')}")
    return header, values


class Rpc:
    def __init__(self, process: subprocess.Popen, socket_path: Path):
        from multiprocessing.connection import Client
        self.process, self.socket_path = process, socket_path
        last = None
        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"EMB server exited {process.returncode} before ready")
            try:
                self.conn = Client(str(socket_path), family="AF_UNIX")
                return
            except (FileNotFoundError, ConnectionRefusedError, OSError) as exc:
                last = exc
                time.sleep(0.25)
        raise TimeoutError(f"EMB RPC socket did not become ready: {socket_path}: {last}")

    def request(self, *arrays, op: str = "request", grid: int = 2):
        _rpc_send(self.conn, {"op": op, "grid": int(grid)}, arrays)
        return _rpc_recv(self.conn)

    def close(self):
        try:
            _rpc_send(self.conn, {"op": "shutdown"})
            _rpc_recv(self.conn)
        except (EOFError, OSError, RuntimeError):
            pass
        self.conn.close()
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)
        self.socket_path.unlink(missing_ok=True)


def _rpc_start(task: str, operation: str, emb: Path, learn: Path, *, grid: int = 2,
               graph_dir: Path | None = None, policy_dir: Path | None = None) -> Rpc:
    socket_path = Path("/tmp") / f"v21img_{task}_{operation}_{os.getpid()}.sock"
    socket_path.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({"GRAPHCRITIC_ROOT": str(ROOT), "V21IMG_ROOT": str(OUT),
                "BOOST_DATASET": "gray", "BOOST_GRAY_VARIANT": "combined",
                "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "experiments"),
        str(ROOT / "third_party/dqc"), str(ROOT / "third_party/qc"), str(ROOT / "third_party/fql"),
        "/home/yjw/BOOST/boost/perception/object_pose_graph"))
    command = [str(emb), str(learn), "serve", task, operation, str(socket_path), "--grid", str(grid)]
    if graph_dir is not None:
        command += ["--graph-dir", str(graph_dir)]
    if policy_dir is not None:
        command += ["--policy-dir", str(policy_dir)]
    process = subprocess.Popen(command, env=env)
    return Rpc(process, socket_path)


def _summary_files(root: Path, stage: str, inputs: list[Path], config: dict,
                   outputs: list[Path], summary: dict, started: float) -> dict:
    return _finish(root, stage, inputs, config, outputs, summary, started)


def input_gate() -> dict:
    import numpy as np
    import h5py
    import shutil
    started = time.perf_counter()
    root = OUT
    root.mkdir(parents=True, exist_ok=True)
    stage = "input_gate"
    output = root / "input_gate.json"
    config = {"expected_rows": EXPECTED_ROWS, "subset_sha256": EXPECTED_SUBSET_SHA,
              "g1_commit": "391ececf7d68724519dd80883a307f0fee21f419", "minimum_disk_free_bytes": 30_000_000_000}
    inputs = [*(p for task in SOURCE for p in _input_paths(task)),
              Path("/home/yjw/data/boost/models/theia-base/model.safetensors"),
              Path("/home/yjw/data/boost/models/theia-base/config.json"),
              Path("/home/yjw/data/boost/models/theia-base/revision.json")]
    cached = _marker(root, stage, inputs, config, [output])
    if cached is not None:
        return cached["summary"]
    errors, records = [], {}
    for task in ("sqwo", "sqwb"):
        source = SOURCE[task]
        if not all(p.is_file() for p in _input_paths(task)):
            errors.append(f"missing input: {task}")
            continue
        digest = _sha(SUBSET[task])
        if digest != EXPECTED_SUBSET_SHA[task]:
            errors.append(f"subset SHA mismatch {task}: {digest}")
        state = np.load(source / "graph/states.npy", mmap_mode="r", allow_pickle=False)
        actions = np.load(source / "graph/actions.npy", mmap_mode="r", allow_pickle=False)
        offsets = np.load(source / "graph/offsets.npy", mmap_mode="r", allow_pickle=False)
        val_demo = np.load(source / "graph/val_demo.npy", mmap_mode="r", allow_pickle=False)
        if state.shape != (EXPECTED_ROWS[task], 37): errors.append(f"{task} states shape {state.shape}")
        if actions.shape != (EXPECTED_ROWS[task], 7): errors.append(f"{task} actions shape {actions.shape}")
        if len(offsets) != 151 or len(val_demo) != 150: errors.append(f"{task} source demo count mismatch")
        with h5py.File(SUBSET[task], "r") as h5:
            names = sorted(h5["data"].keys(), key=lambda x: int(x.removeprefix("demo_")))
            h5_rows = sum(len(h5[f"data/{name}/actions"]) for name in names)
            if h5_rows != EXPECTED_ROWS[task]: errors.append(f"{task} HDF5 rows {h5_rows}")
        if int(offsets[-1]) != EXPECTED_ROWS[task]: errors.append(f"{task} offset rows {int(offsets[-1])}")
        records[task] = {"subset": str(SUBSET[task]), "subset_sha256": digest,
            "source": str(source), "state_shape": list(state.shape), "action_shape": list(actions.shape),
            "offsets_shape": list(offsets.shape), "demo_count": len(val_demo), "hdf5_rows": h5_rows,
            "source_hashes": {str(p): _sha(p) for p in _input_paths(task)}}
    tiny_hub = Path("/home/yjw/.cache/huggingface/hub/models--theaiinstitute--theia-tiny-patch16-224-cddsv")
    tiny_snap = tiny_hub / "snapshots/8ce99426c269617346c30112817f0e694e3cde2d"
    tiny_module = Path("/home/yjw/.cache/huggingface/modules/transformers_modules/theaiinstitute/theia-tiny-patch16-224-cddsv")
    if not (tiny_snap / "config.json").is_file(): errors.append(f"Theia-tiny snapshot missing: {tiny_snap}")
    if not tiny_module.is_dir(): errors.append(f"Theia-tiny remote module cache missing: {tiny_module}")
    model_root = Path("/home/yjw/data/boost/models/theia-base")
    if not all((model_root / name).is_file() for name in ("config.json", "model.safetensors", "revision.json")):
        errors.append(f"Theia-base files missing: {model_root}")
    disk = shutil.disk_usage(root if root.exists() else root.parent)
    if disk.free < 30_000_000_000: errors.append(f"disk free below 30 GB: {disk.free}")
    g1 = Path("/home/yjw/graphcritic/outputs/robomimic/v21img/boost_src")
    try:
        g1_commit = subprocess.check_output(["git", "-C", str(g1), "rev-parse", "HEAD"], text=True).strip()
        g1_status = subprocess.check_output(["git", "-C", str(g1), "status", "--porcelain"], text=True).strip()
        if g1_commit != config["g1_commit"]: errors.append(f"G1 worktree commit mismatch: {g1_commit}")
        if g1_status: errors.append(f"G1 worktree is dirty: {g1_status[:500]}")
    except (OSError, subprocess.CalledProcessError) as exc:
        g1_commit, g1_status = None, str(exc)
        errors.append(f"G1 worktree check failed: {exc}")
    try:
        submodules = subprocess.check_output(["git", "-C", str(ROOT), "submodule", "status", "--recursive"], text=True)
        bad_submodules = [line for line in submodules.splitlines() if line.startswith(("-", "+", "U"))]
        if bad_submodules: errors.append(f"submodule pointers differ or are uninitialized: {bad_submodules}")
    except (OSError, subprocess.CalledProcessError) as exc:
        submodules = str(exc)
        errors.append(f"submodule status failed: {exc}")
    summary = {"passed": not errors, "errors": errors, "datasets": records,
        "theia_base": str(model_root), "theia_tiny_snapshot": str(tiny_snap),
        "theia_tiny_module_cache": str(tiny_module), "disk_free_bytes": int(disk.free),
        "G1_worktree": "/home/yjw/graphcritic/outputs/robomimic/v21img/boost_src",
        "G1_commit": g1_commit, "G1_worktree_status": g1_status,
        "submodule_status": submodules.splitlines() if isinstance(submodules, str) else []}
    if errors:
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        raise RuntimeError(f"input gate failed: {errors}")
    _write_json(output, summary)
    _summary_files(root, stage, inputs, config, [output], summary, started)
    return summary


def _rotation_error(a, b) -> float:
    import numpy as np
    from scipy.spatial.transform import Rotation
    qa, qb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float((Rotation.from_quat(qa) * Rotation.from_quat(qb).inv()).magnitude())


def _rendered_rows(task: str, row_ids, *, include_wrist: bool = True):
    """Yield exact saved-state renders in requested global row order."""
    import h5py
    import numpy as np
    import v21oc_oracle_continuous_adv as oc
    states, actions, offsets, _, _ = _load_source(task)
    env = _env(task, offscreen=True)
    try:
        for tid, (lo0, hi0) in enumerate(zip(offsets[:-1], offsets[1:])):
            lo, hi = int(lo0), int(hi0)
            wanted = np.asarray([int(r) for r in row_ids if lo <= int(r) < hi], dtype=np.int64)
            if not len(wanted): continue
            local = wanted - lo
            with h5py.File(SUBSET[task], "r") as h5:
                name = sorted(h5["data"], key=lambda x: int(x.removeprefix("demo_")))[tid]
                demo = h5[f"data/{name}"]
                env.reset(options={"seed": 0})
                for row, t in zip(wanted, local, strict=True):
                    obs = np.asarray(oc._reset_saved_state(env, demo["states"][int(t)], int(t)), dtype=np.float64)
                    image = render_pair(env.env)
                    yield int(row), image, proprio(env.env), obs
    finally:
        env.close()


def _embed_grid7(task: str, emb: Path, learn: Path, destination: Path) -> dict:
    """Create the requested 7x7 Tiny-token pools without touching G1 outputs."""
    import h5py
    import numpy as np
    import v21oc_oracle_continuous_adv as oc
    started = time.perf_counter()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    states, _, offsets, _, _ = _load_source(task)
    n = len(states)
    outputs = [destination / "pooled7_agent.npy", destination / "pooled7_wrist.npy",
               destination / "pooled7_summary.json"]
    inputs = _input_paths(task) + [OUT / task / name for name in ("pooled_agent.npy", "pooled_wrist.npy")]
    config = {"grid": 7, "pool": "Theia-tiny 14x14 to 7x7 row-major means",
              "render": [224, 224], "dtype": "float16", "state_path": str(SOURCE[task] / "graph/states.npy"),
              "check_rows": 16}
    cached = _marker(destination, "pooled7", inputs, config, outputs)
    if cached is not None:
        return cached["summary"]
    if _sha(SUBSET[task]) != EXPECTED_SUBSET_SHA[task]:
        raise RuntimeError(f"{task} source subset SHA mismatch")
    for path in (OUT / task / "pooled_agent.npy", OUT / task / "pooled_wrist.npy"):
        if not path.is_file():
            raise FileNotFoundError(path)
    pool = _rpc_start(task, "pooled", emb, learn, grid=7)
    temp = destination / f".pooled7.tmp.{os.getpid()}"
    if temp.exists():
        raise RuntimeError(f"stale pooled7 temporary directory exists: {temp}")
    temp.mkdir()
    agent_out = np.lib.format.open_memmap(temp / "pooled7_agent.npy", mode="w+",
                                           dtype=np.float16, shape=(n, 49 * 192))
    wrist_out = np.lib.format.open_memmap(temp / "pooled7_wrist.npy", mode="w+",
                                           dtype=np.float16, shape=(n, 49 * 192))
    old_agent = np.load(OUT / task / "pooled_agent.npy", mmap_mode="r", allow_pickle=False)
    old_wrist = np.load(OUT / task / "pooled_wrist.npy", mmap_mode="r", allow_pickle=False)
    check_rows = set(map(int, np.linspace(0, n - 1, 16, dtype=np.int64)))
    check_rows_sorted = sorted(check_rows)
    check_agent, check_wrist = {}, {}
    cursor = 0
    try:
        with h5py.File(SUBSET[task], "r") as h5:
            names = sorted(h5["data"].keys(), key=lambda x: int(x.removeprefix("demo_")))
            for tid, name in enumerate(names):
                demo = h5[f"data/{name}"]
                lo, hi = int(offsets[tid]), int(offsets[tid + 1])
                if len(demo["states"]) != hi - lo:
                    raise RuntimeError(f"HDF5/source row mismatch {task}/{name}")
                env = _env(task, offscreen=True)
                try:
                    env.reset(options={"seed": 0})
                    batch_images, batch_rows = [], []
                    for local in range(hi - lo):
                        oc._reset_saved_state(env, demo["states"][local], local)
                        batch_images.append(render_pair(env.env))
                        batch_rows.append(lo + local)
                        if len(batch_images) == 64 or local == hi - lo - 1:
                            image_batch = np.stack(batch_images)
                            _, agent_value = pool.request(image_batch[:, 0], grid=7)
                            _, wrist_value = pool.request(image_batch[:, 1], grid=7)
                            if agent_value[0].shape != (len(image_batch), 9408) or wrist_value[0].shape != (len(image_batch), 9408):
                                raise RuntimeError(f"7x7 pool shape mismatch: {agent_value[0].shape}, {wrist_value[0].shape}")
                            rows = np.asarray(batch_rows, dtype=np.int64)
                            agent_out[rows] = agent_value[0]
                            wrist_out[rows] = wrist_value[0]
                            selected_local = [ix for ix, row in enumerate(batch_rows) if row in check_rows]
                            if selected_local:
                                _, old_a = pool.request(image_batch[selected_local, 0], grid=2)
                                _, old_w = pool.request(image_batch[selected_local, 1], grid=2)
                                for offset, ix in enumerate(selected_local):
                                    row = batch_rows[ix]
                                    check_agent[row] = np.asarray(old_a[0][offset], dtype=np.float32)
                                    check_wrist[row] = np.asarray(old_w[0][offset], dtype=np.float32)
                            batch_images.clear()
                            batch_rows.clear()
                    cursor = hi
                finally:
                    env.close()
        agent_out.flush(); wrist_out.flush()
    finally:
        del agent_out, wrist_out
        pool.close()
    if cursor != n:
        raise RuntimeError(f"7x7 embedding row coverage {cursor}/{n}")
    relative_errors = []
    for row in check_rows_sorted:
        for computed, saved in ((check_agent[row], np.asarray(old_agent[row], dtype=np.float32)),
                                (check_wrist[row], np.asarray(old_wrist[row], dtype=np.float32))):
            numerator = float(np.linalg.norm(computed - saved))
            denominator = max(float(np.linalg.norm(saved)), 1e-12)
            relative_errors.append(numerator / denominator)
    max_relative = max(relative_errors, default=float("inf"))
    if len(relative_errors) != 32 or not max_relative <= .1:
        raise RuntimeError(f"2x2 pooling check failed: n={len(relative_errors)} max_relative={max_relative}")
    summary = {"task": task, "rows": n, "pool_shape_per_camera": [n, 9408],
               "dtype": "float16", "check_rows": check_rows_sorted,
               "2x2_relative_error_max": max_relative, "2x2_within_1e-2": max_relative <= .01,
               "2x2_relative_errors": relative_errors,
               "wall_time_s": time.perf_counter() - started}
    _write_json(temp / "pooled7_summary.json", summary)
    for name in ("pooled7_agent.npy", "pooled7_wrist.npy", "pooled7_summary.json"):
        os.replace(temp / name, destination / name)
    temp.rmdir()
    _finish(destination, "pooled7", inputs, config, outputs, summary, started)
    return summary


def embed(task: str, emb: Path, learn: Path, *, grid: int = 2,
          graph_dir: Path | None = None) -> dict:
    if grid == 7:
        destination = Path(graph_dir) if graph_dir is not None else OUT / task
        return _embed_grid7(task, emb, learn, destination)
    if grid != 2:
        raise ValueError(f"unsupported pooling grid: {grid}")
    import cv2
    import h5py
    import numpy as np
    import v21oc_oracle_continuous_adv as oc
    started = time.perf_counter()
    root = OUT / task
    root.mkdir(parents=True, exist_ok=True)
    states, actions, offsets, _, _ = _load_source(task)
    n = len(states)
    files = [root / f"{name}.npy" for name in ("pooled_agent", "pooled_wrist", "proprio", "hand_p", "hand_R", "grip_q")]
    check_dir = root / "check"
    pngs = [check_dir / f"row_{int(row):06d}.png" for row in np.linspace(0, n-1, 16, dtype=np.int64)]
    outputs = files + pngs
    inputs = _input_paths(task)
    config = {"cameras": list(CAMERAS), "render": [224,224], "state_restore": "v21oc._reset_saved_state",
        "proprio_dim": 25, "pool_dtype": "float16", "render_flip_vertical": True,
        "g1_commit": "391ececf7d68724519dd80883a307f0fee21f419"}
    cached = _marker(root, "embed", inputs, config, outputs)
    if cached is not None: return cached["summary"]
    if _sha(SUBSET[task]) != EXPECTED_SUBSET_SHA[task]: raise RuntimeError("subset SHA changed after gate")
    pool = _rpc_start(task, "pooled", emb, learn)
    tmp = root / f".embed.tmp.{os.getpid()}"; tmp.mkdir()
    pooled_agent = np.lib.format.open_memmap(tmp / "pooled_agent.npy", mode="w+", dtype=np.float16, shape=(n,768))
    pooled_wrist = np.lib.format.open_memmap(tmp / "pooled_wrist.npy", mode="w+", dtype=np.float16, shape=(n,768))
    proprio_rows = np.lib.format.open_memmap(tmp / "proprio.npy", mode="w+", dtype=np.float32, shape=(n,25))
    hand_p = np.lib.format.open_memmap(tmp / "hand_p.npy", mode="w+", dtype=np.float32, shape=(n,3))
    hand_R = np.lib.format.open_memmap(tmp / "hand_R.npy", mode="w+", dtype=np.float32, shape=(n,3,3))
    grip_q = np.lib.format.open_memmap(tmp / "grip_q.npy", mode="w+", dtype=np.float32, shape=(n,))
    selected = set(map(int, np.linspace(0,n-1,16,dtype=np.int64)))
    render_check_ids = np.linspace(0,n-1,8,dtype=np.int64)
    render_check = {}
    position_error = rotation_error = gripper_error = 0.0
    try:
        with h5py.File(SUBSET[task], "r") as h5:
            names = sorted(h5["data"].keys(), key=lambda x: int(x.removeprefix("demo_")))
            cursor = 0
            for tid, name in enumerate(names):
                demo = h5[f"data/{name}"]
                lo, hi = int(offsets[tid]), int(offsets[tid+1])
                if len(demo["states"]) != hi-lo:
                    raise RuntimeError(f"HDF5/source row mismatch {task}/{name}")
                env = _env(task, offscreen=True)
                try:
                    env.reset(options={"seed":0})
                    batch_images, batch_rows = [], []
                    for local in range(hi-lo):
                        obs = np.asarray(oc._reset_saved_state(env, demo["states"][local], local), dtype=np.float64)
                        expected = np.asarray(states[lo+local,:9], dtype=np.float64)
                        pos_err = float(np.max(np.abs(obs[:3]-expected[:3])))
                        grip_err = float(np.max(np.abs(obs[7:9]-expected[7:9])))
                        rot_err = _rotation_error(obs[3:7], expected[3:7])
                        position_error=max(position_error,pos_err);gripper_error=max(gripper_error,grip_err);rotation_error=max(rotation_error,rot_err)
                        if pos_err > 1e-4 or grip_err > 1e-4 or rot_err > 1e-3:
                            raise RuntimeError(f"saved-state observation hard check failed row={lo+local}: p={pos_err} q={rot_err} g={grip_err}")
                        raw=env.env; image=render_pair(raw)
                        p=proprio(raw); raw_obs=raw._get_observations(force_update=True)
                        from scipy.spatial.transform import Rotation
                        hand_p[lo+local]=np.asarray(raw_obs["robot0_eef_pos"],dtype=np.float32)
                        hand_R[lo+local]=Rotation.from_quat(np.asarray(raw_obs["robot0_eef_quat"],dtype=np.float64)).as_matrix().astype(np.float32)
                        grip_q[lo+local]=np.float32(5.4*float(np.asarray(raw_obs["robot0_gripper_qpos"]).reshape(-1)[0]-np.asarray(raw_obs["robot0_gripper_qpos"]).reshape(-1)[1])/0.08)
                        proprio_rows[lo+local]=p
                        if lo+local in render_check_ids:
                            render_check[lo+local]=image.copy()
                            duplicate=render_pair(raw)
                            pixel_diff=int(np.max(np.abs(image.astype(np.int16)-duplicate.astype(np.int16))))
                            if pixel_diff>1:raise RuntimeError(f"deterministic render hard check failed row={lo+local}: {pixel_diff}")
                        if lo+local in selected:
                            cv2.imwrite(str(tmp / f"row_{lo+local:06d}.png"),cv2.cvtColor(image[0],cv2.COLOR_RGB2BGR))
                        batch_rows.append(lo+local);batch_images.append(image)
                        if len(batch_images)==64 or local==hi-lo-1:
                            array=np.stack(batch_images)
                            _,agent_value=pool.request(array[:,0])
                            _,wrist_value=pool.request(array[:,1])
                            if agent_value[0].shape!=(len(array),768) or wrist_value[0].shape!=(len(array),768):
                                raise RuntimeError("pooled RPC returned an invalid shape")
                            pooled_agent[np.asarray(batch_rows)]=agent_value[0]
                            pooled_wrist[np.asarray(batch_rows)]=wrist_value[0]
                            batch_rows.clear();batch_images.clear()
                    cursor=hi
                finally:env.close()
        pooled_agent.flush();pooled_wrist.flush();proprio_rows.flush();hand_p.flush();hand_R.flush();grip_q.flush()
    finally:
        pool.close()
    if cursor!=n:raise RuntimeError(f"embedding row coverage {cursor}/{n}")
    # Compare three seeded resets with the pre-camera light wrapper.
    os.environ["V21GF_CAN_DATA_PATH"]=str(SUBSET[task])
    baseline=oc._make_light_env();custom=_env(task,offscreen=True)
    reset_max=0.0
    try:
        for seed in (1000,1001,1002):
            a,_=baseline.reset(options={"seed":seed});b,_=custom.reset(options={"seed":seed})
            reset_max=max(reset_max,float(np.max(np.abs(np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)))))
    finally:baseline.close();custom.close()
    if reset_max>1e-6:raise RuntimeError(f"seeded reset hard check failed max={reset_max}")
    for name in ("pooled_agent","pooled_wrist","proprio","hand_p","hand_R","grip_q"):
        os.replace(tmp/f"{name}.npy",root/f"{name}.npy")
    check_dir.mkdir(exist_ok=True)
    for path in tmp.glob("row_*.png"):os.replace(path,check_dir/path.name)
    tmp.rmdir()
    summary={"task":task,"rows":n,"cameras":list(CAMERAS),"saved_state_position_max_abs":position_error,
        "saved_state_rotation_max_rad":rotation_error,"saved_state_gripper_max_abs":gripper_error,
        "repeat_render_pixel_max":1,"reset_seed_1000_1002_max_abs":reset_max,
        "pool_shape":[n,768],"pool_dtype":"float16","proprio_shape":[n,25],
        "wall_time_s":time.perf_counter()-started}
    outputs=[root/f"{name}.npy" for name in ("pooled_agent","pooled_wrist","proprio","hand_p","hand_R","grip_q")]+[check_dir/p.name for p in pngs]
    _finish(root,"embed",inputs,config,outputs,summary,started)
    return summary


def goals(task: str, graph_dir: Path | None = None, rows_path: Path | None = None) -> dict:
    import numpy as np
    import v21gf_data as data
    started=time.perf_counter();root=OUT/task
    graph=Path(graph_dir) if graph_dir is not None else root/"graph"
    base=graph.parent
    labels=base/("labels_subset" if rows_path is not None else "labels")
    out=base/("goals_subset" if rows_path is not None else "goals")
    out.mkdir(parents=True,exist_ok=True)
    states,actions,offsets,_,constants=_load_source(task)
    selected=np.asarray(np.load(rows_path,allow_pickle=False),dtype=np.int64) if rows_path else np.arange(len(states),dtype=np.int64)
    n=len(selected)
    inputs = _input_paths(task) + [labels / name for name in
        ("candidate_ids.npy", "weights.npy", "map_weights.npy", "map_slot.npy", "candidate_count.npy")]
    inputs += [graph / name for name in ("nodes.npz", "node_z_valid.npy")]
    if rows_path is not None: inputs.append(rows_path)
    output=out/"goals.npy";summary_path=out/"summary.json"
    config={"candidate_goal":"v21gf_data.goal(current_state,row_j_plus_5,phase_closed from v21pm_cs._phase_rows)","shape":[n,65,8],"normalization":"constants mu_z/sigma_z"}
    cached=_marker(out,"goals",inputs,config,[output,summary_path])
    if cached is not None:return cached["summary"]
    data.TASK="square"
    with np.load(graph/"nodes.npz",allow_pickle=False) as z:nodes={k:z[k].copy() for k in z.files}
    ids=np.load(labels/"candidate_ids.npy",mmap_mode="r",allow_pickle=False)
    weights=np.load(labels/"weights.npy",mmap_mode="r",allow_pickle=False)
    map_weights=np.load(labels/"map_weights.npy",mmap_mode="r",allow_pickle=False)
    map_slot=np.load(labels/"map_slot.npy",mmap_mode="r",allow_pickle=False)
    counts=np.load(labels/"candidate_count.npy",mmap_mode="r",allow_pickle=False)
    node_global=offsets[nodes["trial"].astype(np.int64)]+nodes["row"].astype(np.int64)
    pending=out/"goals.pending.npy"
    if pending.exists():pending.unlink()
    goal_file=np.lib.format.open_memmap(pending,mode="w+",dtype=np.float32,shape=(n,65,8))
    goal_file[:]=0
    move_ranges=[]
    for lo in range(0,n,128):
        hi=min(n,lo+128);rows=np.arange(lo,hi,dtype=np.int64)
        active=[];candidate_row=[];candidate_node=[]
        for r in rows:
            c=int(counts[r])
            if c<1 or c>64:raise RuntimeError(f"invalid candidate_count row={r}: {c}")
            cand=np.asarray(ids[r,:c],dtype=np.int64)
            active.extend(cand.tolist());candidate_row.extend([int(selected[r])]*c);candidate_node.extend(cand.tolist())
        cand_global=node_global[np.asarray(candidate_node,dtype=np.int64)]
        target_rows=cand_global+5
        if np.any(target_rows>=len(states)):raise RuntimeError("candidate successor row outside dataset")
        raw_goal=data.goal(np.asarray(states[np.asarray(candidate_row,dtype=np.int64)],dtype=np.float64),
                           np.asarray(states[target_rows],dtype=np.float64)).astype(np.float32)
        raw_goal=(raw_goal-np.asarray(constants["mu_z"],dtype=np.float32))/np.asarray(constants["sigma_z"],dtype=np.float32)
        cursor=0
        for r in rows:
            c=int(counts[r]);g=raw_goal[cursor:cursor+c];cursor+=c
            goal_file[r,:c]=g
            if bool(map_slot[r]):
                mix=np.einsum("i,ij->j",np.asarray(map_weights[r,:c],dtype=np.float64),g.astype(np.float64))
                goal_file[r,64]=mix.astype(np.float32)
            if not np.isfinite(weights[r]).all() or abs(float(np.sum(weights[r]))-1.0)>1e-6:
                raise RuntimeError(f"label weights not normalized at row {r}")
            raw_weight=np.asarray(weights[r],dtype=np.float64)
            goal_raw=goal_file[r].astype(np.float64)*np.asarray(constants["sigma_z"])+np.asarray(constants["mu_z"])
            move=float(np.linalg.norm(np.sum(raw_weight[:,None]*goal_raw,axis=0)[:3]))
            source_row=int(selected[r]);tid=int(np.searchsorted(offsets,source_row,side="right")-1)
            if source_row+5<int(offsets[tid+1]):
                own_raw=data.goal(np.asarray(states[source_row:source_row+1],dtype=np.float64),
                    np.asarray(states[source_row+5:source_row+6],dtype=np.float64))[0]
                move_ranges.append((move,float(np.linalg.norm(own_raw[:3]))))
    goal_file.flush();del goal_file
    os.replace(pending,output)
    vals=np.asarray(move_ranges,dtype=np.float64)
    summary={"task":task,"rows":n,"candidate_count_p50_p90":np.percentile(counts,[50,90]).tolist(),
        "map_slot_fraction":float(np.mean(map_slot)),"weighted_goal_translation_p50_p90":np.percentile(vals[:,0],[50,90]).tolist(),
        "self_5_frame_translation_p50_p90":np.percentile(vals[:,1],[50,90]).tolist(),"goals_finite":bool(np.isfinite(np.load(output,mmap_mode="r")).all())}
    _write_json(summary_path,summary);_finish(out,"goals",inputs,config,[output,summary_path],summary,started)
    return summary


def _gtheta_paths(task: str):
    return OUT/task/"gtheta"


def gtheta(task: str) -> dict:
    import numpy as np
    import jax
    import jax.numpy as jnp
    import optax
    import v21gf_data as data
    import v21iq_inverse as iq
    started=time.perf_counter();root=OUT/task;out=_gtheta_paths(task);out.mkdir(parents=True,exist_ok=True)
    states,actions,offsets,val_demo,constants=_load_source(task);n=len(states)
    inputs=_input_paths(task)+[root/"goals/goals.npy",root/"graph/nodes.npz"]
    model_outputs=[out/f"seed_{seed}.msgpack" for seed in range(5)]+[out/"summary.json"]
    config={"architecture":"v21iq_inverse._model_factory 3x512 MLP", "input_dim":25,"output_dim":35,
        "seeds":[0,1,2,3,4],"optimizer":"AdamW lr=1e-3 wd=1e-4","batch":1024,
        "max_steps":50000,"validation_interval":1000,"early_stop_patience":5}
    cached=_marker(out,"gtheta",inputs,config,model_outputs)
    if cached is not None:return cached["summary"]
    data.TASK="square"
    mu_s=np.asarray(constants["mu_s"],dtype=np.float64);sigma_s=np.asarray(constants["sigma_s"],dtype=np.float64)
    mu_z=np.asarray(constants["mu_z"],dtype=np.float64);sigma_z=np.asarray(constants["sigma_z"],dtype=np.float64)
    norm=((np.asarray(states,dtype=np.float64)-mu_s)/sigma_s).astype(np.float32)
    val_mask=np.repeat(val_demo,np.diff(offsets))
    rows=[]
    for lo,hi in zip(offsets[:-1],offsets[1:]):
        rows.extend(range(int(lo),int(hi)-5))
    rows=np.asarray(rows,dtype=np.int64)
    x_state=norm[rows][:,np.r_[0:9,23:31]]
    zraw=data.goal(np.asarray(states[rows],dtype=np.float64),np.asarray(states[rows+5],dtype=np.float64))
    zbar=((zraw-mu_z)/sigma_z).astype(np.float32)
    x=np.concatenate((x_state,zbar),axis=1).astype(np.float32)
    y=np.asarray(actions[rows[:,None]+np.arange(5)].reshape(-1,35),dtype=np.float32)
    train_ids=np.flatnonzero(~val_mask[rows]);val_ids=np.flatnonzero(val_mask[rows])
    if not len(train_ids) or not len(val_ids):raise RuntimeError("gtheta train/validation rows are empty")
    model=iq._model_factory(action_dim=35)
    @jax.jit
    def eval_loss(params,bx,by):return jnp.mean(jnp.square(model.apply({"params":params},bx)-by))
    records=[]
    for seed in range(5):
        params=model.init(jax.random.PRNGKey(seed),jnp.zeros((1,25),dtype=jnp.float32))["params"]
        optimizer=optax.adamw(1e-3,weight_decay=1e-4);opt_state=optimizer.init(params)
        @jax.jit
        def update(local_params, local_state, bx, by):
            def loss_fn(p):return jnp.mean(jnp.square(model.apply({"params":p},bx)-by))
            loss,grad=jax.value_and_grad(loss_fn)(local_params)
            updates,local_state=optimizer.update(grad,local_state,local_params)
            return optax.apply_updates(local_params,updates),local_state,loss
        rng=np.random.default_rng(seed);best=np.inf;best_step=0;best_params=params;misses=0;history=[]
        val_x=jnp.asarray(x[val_ids]);val_y=jnp.asarray(y[val_ids])
        for step in range(1,50001):
            pick=train_ids[rng.integers(0,len(train_ids),1024)]
            params,opt_state,train_loss=update(params,opt_state,jnp.asarray(x[pick]),jnp.asarray(y[pick]))
            if step%1000:continue
            value=float(eval_loss(params,val_x,val_y))
            history.append({"step":step,"val_mse":value,"train_mse":float(train_loss)})
            if value<best:best=value;best_step=step;best_params=params;misses=0
            else:misses+=1
            print(f"{task} gtheta seed={seed} step={step}/50000 val_mse={value:.8g}",flush=True)
            if misses>=5:break
        import flax.serialization as serial
        path=model_outputs[seed];temporary=path.with_suffix(".msgpack.tmp")
        with temporary.open("xb") as stream:stream.write(serial.to_bytes(jax.device_get(best_params)));stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
        records.append({"seed":seed,"steps":step,"best_step":best_step,"val_mse":best,"history":history,"sha256":_sha(path)})
    summary={"task":task,"training_pairs":int(len(train_ids)),"validation_pairs":int(len(val_ids)),
        "models":records,"wall_time_s":time.perf_counter()-started,"devices":[str(d) for d in jax.devices()]}
    _write_json(out/"summary.json",summary);_finish(out,"gtheta",inputs,config,model_outputs,summary,started)
    return summary


def _inverse_predictor(task: str):
    import jax
    import jax.numpy as jnp
    import flax.serialization as serial
    import numpy as np
    import v21iq_inverse as iq
    model=iq._model_factory(action_dim=35)
    template=model.init(jax.random.PRNGKey(0),jnp.zeros((1,25),dtype=jnp.float32))["params"]
    params=[serial.from_bytes(template,_gtheta_paths(task).joinpath(f"seed_{seed}.msgpack").read_bytes()) for seed in range(5)]
    @jax.jit
    def apply(value):
        predictions = [model.apply({"params":p}, value) for p in params]
        return jnp.mean(jnp.stack(predictions, axis=0), axis=0)
    def predict(value):return np.clip(np.asarray(apply(np.asarray(value,dtype=np.float32)),dtype=np.float32),-1.0,1.0)
    return predict


def _state_features(observation, previous):
    import numpy as np
    import v21gf_data as data
    data.TASK="square"
    return np.asarray(data.state(np.asarray(observation,dtype=np.float64),
        None if previous is None else np.asarray(previous,dtype=np.float64)),dtype=np.float64)


def _env_worker(worker_id, task_queue, messages, reply_queue, task: str, horizon: int):
    for key,value in {"CUDA_VISIBLE_DEVICES":"","JAX_PLATFORMS":"cpu","OMP_NUM_THREADS":"1",
        "MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}.items():os.environ[key]=value
    try:
        import numpy as np
        import v21oc_oracle_continuous_adv as oc
        env=_env(task,offscreen=True);raw=env.env
        messages.put(("ready",worker_id,{"torch_loaded":"torch" in sys.modules,"jax_loaded":"jax" in sys.modules,
            "horizon":horizon,"observation_dim":23,"action_dim":7}))
        serial=0
        while True:
            item=task_queue.get()
            if item is None:break
            try:
                seed=int(item["seed"]);obs,_=env.reset(options={"seed":seed})
                last_action=np.zeros(7,dtype=np.float32);previous=None;frame=0;decision=0;success=False;done=False;truth=[];last_info={}
                while frame<horizon and not done:
                    current=np.asarray(obs,dtype=np.float64)
                    images=render_pair(raw);prop=proprio(raw)
                    from scipy.spatial.transform import Rotation
                    p=np.asarray(raw._get_observations(force_update=True)["robot0_eef_pos"],dtype=np.float64)
                    R=Rotation.from_quat(np.asarray(raw._get_observations(force_update=True)["robot0_eef_quat"],dtype=np.float64)).as_matrix()
                    gpos=np.asarray(raw._get_observations(force_update=True)["robot0_gripper_qpos"],dtype=np.float64).reshape(-1)
                    req=(worker_id,serial);serial+=1
                    messages.put(("action_request",worker_id,req,seed,decision,frame,current,
                        None if previous is None else np.asarray(previous,dtype=np.float64),images,prop,p,R,
                        float(5.4*(gpos[0]-gpos[1])/0.08),last_action.copy()))
                    reply=reply_queue.get(timeout=300.0)
                    if tuple(reply[:1])!=(req,) or reply[1]!="ok":raise RuntimeError(f"actor response mismatch: {reply[:2]}")
                    actions=np.asarray(reply[2],dtype=np.float32).reshape(5,7);detail=dict(reply[3])
                    try:
                        target=next(x for x in getattr(raw,"nuts",[]) if "square" in str(getattr(x,"name","")).lower())
                        grasp=bool(raw._check_grasp(gripper=raw.robots[0].gripper,object_geoms=target))
                        body_id=raw.sim.model.body_name2id(target.root_body)
                        obj_pos=np.asarray(raw.sim.data.body_xpos[body_id],dtype=np.float64).tolist()
                    except Exception:
                        grasp=False;obj_pos=None
                    truth.append({"decision":decision,"frame":frame,"grasp_true":grasp,
                        "object_position":obj_pos,"gripper_command":actions[:,6].astype(float).tolist(),"policy":detail})
                    for action in actions:
                        if frame>=horizon or done:break
                        previous=np.asarray(obs,dtype=np.float64).copy()
                        obs,reward,terminated,truncated,last_info=env.step(np.clip(action,-1,1))
                        last_action=np.asarray(action,dtype=np.float32);frame+=1
                        success=bool(success or float(reward)>0 or float(last_info.get("success",0))>0)
                        done=bool(terminated or truncated)
                    decision+=1
                messages.put(("task_done",worker_id,{"seed":seed,"success":success,"length":frame,
                    "decision_count":decision,"truth":truth,"last_info_success":float(last_info.get("success",0))}))
            except BaseException as exc:
                messages.put(("task_error",worker_id,{"seed":item.get("seed"),"error":str(exc),
                    "error_type":type(exc).__name__,"traceback":traceback.format_exc()}));break
        env.close()
    except BaseException as exc:
        messages.put(("worker_error",worker_id,{"error":str(exc),"error_type":type(exc).__name__,
            "traceback":traceback.format_exc()}))
    finally:messages.put(("stopped",worker_id,None))


class _Workers:
    def __init__(self,task:str,count:int,horizon:int=HORIZON):
        self.count=count;ctx=mp.get_context("spawn");self.tasks=ctx.Queue();self.messages=ctx.Queue()
        self.replies=[ctx.Queue() for _ in range(count)]
        self.processes=[ctx.Process(target=_env_worker,args=(i,self.tasks,self.messages,self.replies[i],task,horizon)) for i in range(count)]
        for process in self.processes:process.start()
        self.ready={}
        while len(self.ready)<count:
            kind,wid,payload=self.messages.get(timeout=300)
            if kind in ("worker_error","task_error"):raise RuntimeError(json.dumps(payload))
            if kind=="ready":self.ready[wid]=payload
        if any(x["torch_loaded"] or x["jax_loaded"] for x in self.ready.values()):
            raise RuntimeError(f"env worker imported torch/jax: {self.ready}")

    def close(self):
        for _ in self.processes:self.tasks.put(None)
        stopped=set();deadline=time.monotonic()+180
        while len(stopped)<len(self.processes) and time.monotonic()<deadline:
            try:
                kind,wid,_=self.messages.get(timeout=1)
                if kind=="stopped":stopped.add(wid)
            except Exception:pass
        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():process.terminate();process.join(timeout=5)
        return {"workers":self.count,"stopped":len(stopped)}


def _eval_stage(task:str,mode:str,step:int|None,emb:Path,learn:Path,
                graph_dir:Path|None=None,grid:int=2,policy_dir:Path|None=None,
                eval_dir:Path|None=None,seeds:tuple[int,...]=SEEDS,horizon:int=HORIZON)->dict:
    import numpy as np
    import psutil
    import v21gf_data as data
    from scipy.spatial.transform import Rotation
    started=time.perf_counter();root=OUT/task
    graph_dir=Path(graph_dir) if graph_dir is not None else root/"graph"
    policy_dir=Path(policy_dir) if policy_dir is not None else root/mode
    stage="eval_teacher" if mode=="teacher" else f"eval_{mode}_{step}"
    g2_teacher = mode == "teacher" and graph_dir != root/"graph"
    out=Path(eval_dir) if eval_dir is not None else (graph_dir.parent/stage) if graph_dir != root/"graph" else root/stage
    out.mkdir(parents=True,exist_ok=True)
    episode_file=out/"episodes.jsonl";summary_path=out/"summary.json"
    inputs=_input_paths(task)+[root/n for n in ("proprio.npy","hand_p.npy","hand_R.npy","grip_q.npy")]
    inputs += [graph_dir/name for name in ("nodes.npz","phi_nodes.npy","node_cost.npy",
        "node_z.npy","node_z_valid.npy","psi_rows.npy","z_stats.npz","tau_kappa.npz")]
    inputs += [root/"gtheta/summary.json"]
    if mode!="teacher":
        inputs += [root/"tokens_summary.json",root/"graph/pca_wrist.npz",policy_dir/"norm.npz",policy_dir/f"ema_{step}.pt"]
    inputs += [_gtheta_paths(task)/f"seed_{seed}.msgpack" for seed in range(5)]
    if mode!="teacher":stage_op=f"eval_{mode}_{step}"
    else:stage_op="teacher"
    config={"mode":mode,"checkpoint":step,"seeds":list(seeds),"horizon":int(horizon),
        "decision_interval":5,"action_repeats":5,"flow_euler_steps":10,"gtheta_seed_ensemble":5,
        "g1_commit":"391ececf7d68724519dd80883a307f0fee21f419"}
    if g2_teacher:
        config.update(grid=grid, graph_dir=str(graph_dir))
        inputs += [graph_dir / name for name in ("head_final.pt", "head_config.json", "head_norm.npz", "phi_rows.npy")]
    if (out/f"{stage}.done.json").is_file():
        cached=_marker(out,stage,inputs,config,[episode_file,summary_path]);return cached["summary"]
    if mode!="teacher":
        rpc=_rpc_start(task,stage_op,emb,learn,grid=grid,graph_dir=graph_dir,policy_dir=policy_dir);predictor=_inverse_predictor(task)
    else:
        rpc=_rpc_start(task,"teacher",emb,learn,grid=grid,graph_dir=graph_dir);predictor=_inverse_predictor(task)
    data.TASK="square";states,actions,offsets,val_demo,constants=_load_source(task)
    condition_check = None
    if g2_teacher:
        try:
            check_rows = np.linspace(0, len(states) - 1, 8, dtype=np.int64)
            images = np.stack([sample[1] for sample in _rendered_rows(task, check_rows)])
            header, values = rpc.request(images, op="phi_features")
            expected = np.load(graph_dir / "phi_rows.npy", mmap_mode="r", allow_pickle=False)[check_rows]
            with np.load(graph_dir / "tau_kappa.npz", allow_pickle=False) as data_file:
                tau = float(data_file["tau"])
            ratios = np.linalg.norm(values[0] - expected, axis=1) / tau
            condition_check = {"rows": check_rows.tolist(), "distance_over_tau": ratios.tolist(),
                               "max_distance_over_tau": float(ratios.max()),
                               "within_0_1": bool(np.all(ratios <= .1)),
                               "peak_cuda_bytes": header["peak_cuda_bytes"]}
            print(json.dumps({"task": task, "phi_eval_check": condition_check}), flush=True)
            if not np.all(ratios <= .5):
                raise RuntimeError(f"{task} teacher feature check exceeds 0.5: {ratios}")
        except BaseException:
            rpc.close()
            raise
    elif mode != "teacher":
        valid_rows = np.concatenate([np.arange(int(lo) + 5, int(hi), dtype=np.int64)
                                     for lo, hi in zip(offsets[:-1], offsets[1:]) if int(hi) - int(lo) > 5])
        check_rows = valid_rows[np.linspace(0, len(valid_rows) - 1, 8, dtype=np.int64)]
        check_records = list(_rendered_rows(task, check_rows))
        check_images = np.stack([record[1] for record in check_records])
        check_proprio = np.stack([record[2] for record in check_records]).astype(np.float32)
        check_header, _ = rpc.request(check_images, check_proprio, check_rows, op="condition_check")
        condition_check = {key: value for key, value in check_header.items() if key != "arrays"}
        if not condition_check.get("passed") or float(condition_check.get("condition_max_abs_delta", math.inf)) > 5e-2:
            rpc.close()
            raise RuntimeError(f"eval condition hard check failed: {condition_check}")
    done={}
    if episode_file.is_file():
        for line in episode_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row=json.loads(line);done[int(row["seed"])]=row
        if any(seed not in seeds for seed in done):raise RuntimeError("unexpected existing eval seed")
    pending=[seed for seed in seeds if seed not in done]
    cap=int(os.environ.get("V21IMG_MEMORY_MAX_BYTES","0"))
    main_pss=int(psutil.Process(os.getpid()).memory_full_info().pss)
    worker_count=1
    pool=_Workers(task,1,horizon=horizon)
    try:
        proc_pss=[]
        for process in pool.processes:
            proc_pss.append(int(psutil.Process(process.pid).memory_full_info().pss))
        mw=max(proc_pss,default=1)
        if cap>0:
            worker_count=max(1,min(6,math.floor((0.8*cap-main_pss-300_000_000)/max(1,mw))))
            if g2_teacher:
                reduction = int(os.environ.get("V21IMG_G2_EVAL_WORKER_REDUCTION", "0"))
                worker_count = max(1, worker_count - reduction)
        worker_count=min(worker_count,max(1,len(pending)))
        if worker_count>1:
            pool.close();pool=_Workers(task,worker_count,horizon=horizon)
        workers=pool
        for seed in pending:workers.tasks.put({"seed":int(seed)})
        remaining=len(pending);last_decision={}
        with np.load(graph_dir/"nodes.npz",allow_pickle=False) as z:nodes={k:z[k].copy() for k in z.files}
        node_global=offsets[nodes["trial"].astype(np.int64)]+nodes["row"].astype(np.int64)
        while remaining:
            message=workers.messages.get(timeout=600)
            kind,wid,payload=message[:3]
            if kind=="action_request":
                _,_,req,seed,decision,frame,obs,previous,image,prop,p,R,grip,last_action=message
                state=_state_features(obs,previous)
                mu_s=np.asarray(constants["mu_s"],dtype=np.float64);sigma_s=np.asarray(constants["sigma_s"],dtype=np.float64)
                state_norm=((state-mu_s)/sigma_s).astype(np.float32)
                info={"state":state,"images":np.asarray(image,dtype=np.uint8),"proprio":np.asarray(prop,dtype=np.float32),
                    "seed":int(seed),"decision":int(decision),"state_norm":state_norm,"grip":float(grip),"rpc":rpc}
                previous_info=last_decision.get(seed)
                if mode=="teacher":
                    zhat=np.zeros(7,dtype=np.float32);mprev=0.0
                    if previous_info is not None:
                        op,orr,og=previous_info;zhat[:3]=orr.T@(state[:3]-op)
                        zhat[3:6]=(Rotation.from_matrix(orr).inv()*Rotation.from_quat(state[3:7])).as_rotvec();zhat[6]=og;mprev=1.0
                    rpc_header,rpc_arrays=rpc.request(image,zhat,np.asarray([mprev],np.float32),np.asarray([grip],np.float32))
                    cand=np.asarray(rpc_arrays[0][0],dtype=np.int64);mwgt=np.asarray(rpc_arrays[1][0],dtype=np.float64)
                    energy=np.asarray(rpc_arrays[3][0],dtype=np.float64);count=int(rpc_header["candidate_count"])
                    goal_ids=cand[:count];target_rows=node_global[goal_ids]+5
                    raw_goals=data.goal(np.repeat(state[None],count,axis=0),np.asarray(states[target_rows],np.float64))
                    goal_norm=(raw_goals-np.asarray(constants["mu_z"]))/np.asarray(constants["sigma_z"])
                    if bool(rpc_header["map_slot"]):zbar=np.sum(mwgt[:count,None]*goal_norm,axis=0)
                    else:zbar=goal_norm[int(np.argmin(energy[:count]))]
                    x=np.concatenate((state_norm[np.r_[0:9,23:31]],np.asarray(zbar,dtype=np.float32))).astype(np.float32)[None]
                    action=predictor(x)[0].reshape(5,7)
                    detail={"policy":"teacher","candidate_count":count,"map_slot":bool(rpc_header["map_slot"]),
                        "phase_closed":None,"mprev":int(mprev),"zbar":np.asarray(zbar).tolist()}
                else:
                    # RPC action output is calculated with the exact cached preprocessing and checkpoint.
                    # Final input needs the six-D position/rotation displacement plus prior executed gripper action.
                    if previous_info is not None:
                        oldp,oldR,oldg=previous_info
                        zhat=np.r_[oldR.T@(state[:3]-oldp),
                            (Rotation.from_matrix(oldR).inv()*Rotation.from_quat(state[3:7])).as_rotvec(),oldg].astype(np.float32)
                    else:zhat=np.zeros(7,dtype=np.float32)
                    # Reissue with the correct seven-dimensional motion state.
                    rpc_header,rpc_arrays=rpc.request(image[None],prop[None],zhat[None],
                        np.asarray([0 if previous_info is None else 1],dtype=np.float32),np.asarray([[seed,decision]],dtype=np.int64))
                    if mode=="bc":action=np.clip(np.asarray(rpc_arrays[0][0],dtype=np.float32).reshape(16,7)[:5],-1,1)
                    else:
                        zbar=np.asarray(rpc_arrays[0][0],dtype=np.float32)
                        action=predictor(np.concatenate((state_norm[np.r_[0:9,23:31]],zbar))[None])[0].reshape(5,7)
                    detail={"policy":mode,"phase_closed":None,"mprev":int(previous_info is not None)}
                last_decision[seed]=(np.asarray(p,dtype=np.float64),np.asarray(R,dtype=np.float64),float(action[-1,6]))
                workers.replies[wid].put((req,"ok",np.asarray(action,dtype=np.float32),detail))
            elif kind=="task_done":
                truth_path=out/f"sim_truth_seed_{payload['seed']}.json"
                _write_json(truth_path,{"seed":payload["seed"],"decisions":payload["truth"]})
                row={k:payload[k] for k in ("seed","success","length","decision_count","last_info_success")}
                row["sim_truth_path"]=str(truth_path)
                if g2_teacher:
                    row["grasp_ever"] = any(bool(item["grasp_true"]) for item in payload["truth"])
                with episode_file.open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n");stream.flush();os.fsync(stream.fileno())
                done[int(row["seed"])]=row;remaining-=1
                print(f"{task}/{stage} episode={len(done)}/50 seed={row['seed']} success={int(row['success'])}",flush=True)
            elif kind in ("worker_error","task_error"):
                raise RuntimeError(json.dumps(payload,ensure_ascii=False))
        pool_stats=workers.close();pool=None
    finally:
        if pool is not None:pool.close()
        rpc.close()
    episodes=[done[s] for s in seeds]
    successful=[int(x["length"]) for x in episodes if x["success"]]
    summary={"task":task,"mode":mode,"checkpoint":step,"episodes":len(episodes),"successes":len(successful),
        "success_rate":len(successful)/len(seeds),"success_length_p50":float(np.median(successful)) if successful else None,
        "success_length_p90":float(np.percentile(successful,90)) if successful else None,"seeds":list(seeds),
        "workers":worker_count,"worker_memory_formula":{"MemoryMax_bytes":cap,"M0_bytes":main_pss,"Mw_bytes":mw,
            "W":worker_count,"formula":"clamp(floor((0.8*MemoryMax-M0-0.3GB)/Mw),1,6)"},
        "condition_check":condition_check,"wall_time_s":time.perf_counter()-started,"worker_shutdown":pool_stats}
    if g2_teacher:
        summary["grasp_ever_count"] = sum(bool(row["grasp_ever"]) if "grasp_ever" in row
            else any(bool(x["grasp_true"]) for x in _json(Path(row["sim_truth_path"]))["decisions"])
            for row in episodes)
        summary["grasp_ever_fraction"] = summary["grasp_ever_count"] / len(episodes)
    _write_json(summary_path,summary)
    _finish(out,stage,inputs,config,[episode_file,summary_path],summary,started)
    return summary


def tokens(task: str, emb: Path, learn: Path, *, verify: bool = True) -> dict:
    import numpy as np
    import h5py
    import v21oc_oracle_continuous_adv as oc
    started=time.perf_counter();root=OUT/task;states,_,offsets,_,_=_load_source(task);n=len(states)
    out=root/"tokens.npy";summary_path=root/"tokens_summary.json"
    inputs=_input_paths(task)+[root/f"{x}.npy" for x in ("pooled_agent","pooled_wrist","proprio","hand_p","hand_R","grip_q")]
    config={"shape":[n,196,768],"dtype":"float16","input":"agentview render, frozen Theia-base forward_feature","batch":64,
        "verification_rows":16 if verify else 0,"verification_metric":"per-row L2 relative error" if verify else "not run",
        "verification_limit":0.05 if verify else None,
        "g1_commit":"391ececf7d68724519dd80883a307f0fee21f419"}
    cached=_marker(root,"tokens",inputs,config,[out,summary_path])
    if cached is not None:return cached["summary"]
    tmp=root/f".tokens.new.{os.getpid()}.npy.tmp"
    if tmp.exists():raise RuntimeError(f"token temp path already exists: {tmp}")
    tokens_file=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float16,shape=(n,196,768))
    rpc=_rpc_start(task,"tokens",emb,learn)
    fixed=np.linspace(0,n-1,16,dtype=np.int64) if verify else np.empty(0,dtype=np.int64)
    fixed_images={}
    env=_env(task,offscreen=True)
    try:
        with h5py.File(SUBSET[task],"r") as h5:
            names=sorted(h5["data"].keys(),key=lambda x:int(x.removeprefix("demo_")))
            batch=[];batch_rows=[]
            for tid,name in enumerate(names):
                demo=h5[f"data/{name}"];lo,hi=int(offsets[tid]),int(offsets[tid+1])
                env.reset(options={"seed":0})
                for local in range(hi-lo):
                    oc._reset_saved_state(env,demo["states"][local],local)
                    global_row=lo+local
                    batch_rows.append(global_row)
                    batch.append(env.env.sim.render(width=224,height=224,camera_name=CAMERAS[0])[::-1].astype(np.uint8,copy=False))
                    if verify and global_row in fixed:fixed_images[global_row]=batch[-1].copy()
                    if len(batch)==64 or global_row==n-1:
                        _,values=rpc.request(np.stack(batch));value=values[0]
                        if value.shape!=(len(batch),196,768) or value.dtype!=np.float16:raise RuntimeError(f"base token RPC shape/dtype {value.shape}/{value.dtype}")
                        tokens_file[np.asarray(batch_rows,dtype=np.int64)]=value
                        batch.clear();batch_rows.clear()
        tokens_file.flush();del tokens_file
        if verify:
            images=np.stack([fixed_images[int(row)] for row in fixed])
            _,values=rpc.request(images);recomputed=values[0]
            cache=np.load(tmp,mmap_mode="r",allow_pickle=False)
            saved=np.asarray(cache[fixed],dtype=np.float32)
            numerator=np.linalg.norm(recomputed.astype(np.float32)-saved,axis=(1,2))
            denominator=np.maximum(np.linalg.norm(saved,axis=(1,2)),1e-12)
            relative=(numerator/denominator).astype(np.float64)
            max_relative=float(relative.max())
            if not np.all(relative<=0.05):raise RuntimeError(f"token readback relative check failed: {relative.tolist()}")
            del cache
        else:
            relative=np.empty(0,dtype=np.float64);max_relative=None
    finally:
        env.close();rpc.close()
    os.replace(tmp,out)
    summary={"task":task,"shape":[n,196,768],"dtype":"float16","bytes":out.stat().st_size,
        "cache_source":"newly_rendered","reused_partial_token_temp":False,
        "verification_rows":fixed.tolist(),"verification_relative_errors":relative.tolist(),
        "verification_max_relative":max_relative,"verification_limit":0.05 if verify else None,
        "verification_performed":bool(verify),"wall_time_s":time.perf_counter()-started}
    _write_json(summary_path,summary);_finish(root,"tokens",inputs,config,[out,summary_path],summary,started)
    return summary


def evaluate(task: str, action: str, emb: Path, learn: Path, *,
             graph_dir: Path | None = None, grid: int = 2,
             policy_dir: Path | None = None, eval_dir: Path | None = None,
             seeds: tuple[int, ...] = SEEDS, horizon: int = HORIZON) -> dict:
    if action=="eval_teacher":return _eval_stage(task,"teacher",None,emb,learn,graph_dir,grid)
    if action.startswith("eval_final_"):
        return _eval_stage(task,"final",int(action.rsplit("_",1)[1]),emb,learn,graph_dir,grid,
                           policy_dir,eval_dir,seeds,horizon)
    if action.startswith("eval_bc_"):
        return _eval_stage(task,"bc",int(action.rsplit("_",1)[1]),emb,learn,graph_dir,grid,
                           policy_dir,eval_dir,seeds,horizon)
    raise ValueError(action)


def main() -> int:
    parser=argparse.ArgumentParser();parser.add_argument("command");parser.add_argument("task",choices=tuple(SOURCE));parser.add_argument("emb",nargs="?",default=str(EMB_DEFAULT));parser.add_argument("learn",nargs="?",default=str(LEARN_DEFAULT))
    parser.add_argument("--grid",type=int,choices=(2,7),default=2)
    parser.add_argument("--graph-dir",type=Path)
    parser.add_argument("--rows",type=Path)
    parser.add_argument("--policy-dir",type=Path);parser.add_argument("--eval-dir",type=Path)
    parser.add_argument("--seeds",type=int,nargs="+");parser.add_argument("--horizon",type=int,default=HORIZON)
    args=parser.parse_args()
    command=args.command;emb=Path(args.emb);learn=Path(args.learn)
    if command=="input_gate":input_gate()
    elif command=="embed":embed(args.task,emb,learn,grid=args.grid,graph_dir=args.graph_dir)
    elif command=="goals":goals(args.task,args.graph_dir,args.rows)
    elif command=="gtheta":gtheta(args.task)
    elif command=="tokens":tokens(args.task,emb,learn)
    elif command.startswith("eval_"):evaluate(args.task,command,emb,learn,graph_dir=args.graph_dir,grid=args.grid,
        policy_dir=args.policy_dir,eval_dir=args.eval_dir,seeds=tuple(args.seeds) if args.seeds else SEEDS,horizon=args.horizon)
    else:parser.error(f"unknown command: {command}")
    return 0


if __name__=="__main__":raise SystemExit(main())
