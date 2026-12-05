"""Single candidate-table, kNN, energy, and planner-selection implementation."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import hashlib

import numpy as np


@dataclass
class CandTable:
    cand_index: np.ndarray
    cand_onew: np.ndarray
    cand_C_self: np.ndarray
    cand_C_succ: np.ndarray
    cand_succ_index: np.ndarray
    cand_is_online: np.ndarray
    sha256: str = ""
    kappa: float | None = None
    highest_precision: bool = False
    _device_features: object = field(default=None, repr=False)
    _device_norm2: object = field(default=None, repr=False)

    def __len__(self):
        return int(len(self.cand_index))


@dataclass
class ResultRow:
    idx16: np.ndarray
    dist16: np.ndarray
    in_E: np.ndarray
    energy16: np.ndarray
    E_size: int
    nearest_dist: float


@dataclass
class Result:
    idx16: np.ndarray
    dist16: np.ndarray
    in_E: np.ndarray
    energy16: np.ndarray
    E_size: np.ndarray
    nearest_dist: np.ndarray

    def row(self, index: int) -> ResultRow:
        i = int(index)
        return ResultRow(self.idx16[i], self.dist16[i], self.in_E[i], self.energy16[i],
                         int(self.E_size[i]), float(self.nearest_dist[i]))


def build_candidate_table(rows, episodes, C_row, *, offline_rows: int) -> CandTable:
    """Build eligible j -> j+5 rows from per-row (episode, frame, length) metadata."""
    observations = np.asarray(rows)
    costs = np.asarray(C_row, dtype=np.float64)
    episode_meta = np.asarray(episodes, dtype=np.int64)
    if observations.ndim != 2 or observations.shape[1] == 0:
        raise ValueError(f"rows must be [N,D] with D > 0, got {observations.shape}")
    if episode_meta.shape != (len(observations), 3) or costs.shape != (len(observations),):
        raise ValueError("episodes/C_row do not match observation rows")
    row_index = np.arange(len(observations), dtype=np.int64)
    within_episode = episode_meta[:, 1] + 5 <= episode_meta[:, 2] - 1
    in_range = row_index + 5 < len(observations)
    valid = within_episode & in_range
    successors = row_index[valid] + 5
    valid_rows = row_index[valid]
    valid = episode_meta[valid_rows, 0] == episode_meta[successors, 0]
    candidate_rows = valid_rows[valid]
    successor_rows = candidate_rows + 5
    finite_successor = np.isfinite(costs[successor_rows])
    candidate_rows = candidate_rows[finite_successor]
    successor_rows = successor_rows[finite_successor]
    if len(candidate_rows) < 16:
        raise ValueError(f"candidate table has only {len(candidate_rows)} eligible rows")
    return CandTable(
        cand_index=candidate_rows.astype(np.int64, copy=False),
        cand_onew=np.asarray(observations[candidate_rows], dtype=np.float32),
        cand_C_self=costs[candidate_rows].astype(np.float64, copy=True),
        cand_C_succ=costs[successor_rows].astype(np.float64, copy=True),
        cand_succ_index=successor_rows.astype(np.int64, copy=False),
        cand_is_online=(candidate_rows >= int(offline_rows)),
    )


def save_candidate_table(table: CandTable, path: Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, cand_index=table.cand_index, cand_onew=table.cand_onew,
                 cand_C_self=table.cand_C_self, cand_C_succ=table.cand_C_succ,
                 cand_succ_index=table.cand_succ_index, cand_is_online=table.cand_is_online)
    temp.replace(path)
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    table.sha256 = h.hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(table.sha256 + "\n")
    return table.sha256


def load_candidate_table(path: Path) -> CandTable:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    digest = h.hexdigest()
    sha_path = path.with_suffix(path.suffix + ".sha256")
    if sha_path.exists() and sha_path.read_text().strip() != digest:
        raise ValueError(f"candidate table sha256 mismatch: {path}")
    with np.load(path, allow_pickle=False) as values:
        return CandTable(**{name: values[name].copy() for name in (
            "cand_index", "cand_onew", "cand_C_self", "cand_C_succ",
            "cand_succ_index", "cand_is_online")}, sha256=digest)


@lru_cache(maxsize=4)
def _topk_function(count: int, highest_precision: bool = False):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def nearest(query, features, feature_norm2):
        query_norm2 = jnp.sum(query * query, axis=1, keepdims=True)
        product = (jnp.matmul(2.0 * query, features.T, precision="highest")
                   if highest_precision else (2.0 * query) @ features.T)
        d2 = jnp.maximum(query_norm2 + feature_norm2[None, :] - product, 0.0)
        values, indices = jax.lax.top_k(-d2, count)
        return indices
    return nearest


def query_candidates(q_onew, table: CandTable, tau: float, kappa: float, k: int = 16) -> Result:
    """GPU float32 shortlist (k+16), float64 exact rerank, and shared E/energy."""
    query = np.asarray(q_onew, dtype=np.float32)
    if query.ndim == 1:
        query = query[None, :]
    if query.ndim != 2 or query.shape[1] != table.cand_onew.shape[1]:
        raise ValueError(f"q_onew must be [Q,{table.cand_onew.shape[1]}], got {query.shape}")
    if len(table) < k:
        raise ValueError(f"candidate table size {len(table)} < k={k}")
    import jax
    import jax.numpy as jnp
    if table._device_features is None:
        table._device_features = jnp.asarray(table.cand_onew, dtype=jnp.float32)
        table._device_norm2 = jnp.sum(table._device_features * table._device_features, axis=1)
    top_count = min(k + 16, len(table))
    nearest = _topk_function(top_count, table.highest_precision)
    count = len(query)
    idx16 = np.empty((count, k), dtype=np.int64)
    dist16 = np.empty((count, k), dtype=np.float64)
    # Preserve the specified 4,096-query outer chunk while limiting each GPU
    # distance matrix to 128 queries. This only tiles independent queries; the
    # candidate axis and float32 shortlist calculation are unchanged.
    for start in range(0, count, 4096):
        end = min(start + 4096, count)
        for tile_start in range(start, end, 128):
            tile_end = min(tile_start + 128, end)
            q32 = jnp.asarray(query[tile_start:tile_end], dtype=jnp.float32)
            shortlist = np.asarray(nearest(q32, table._device_features, table._device_norm2), dtype=np.int64)
            exact_query = query[tile_start:tile_end].astype(np.float64)
            exact_features = table.cand_onew[shortlist].astype(np.float64)
            exact = np.sqrt(np.sum((exact_query[:, None, :] - exact_features) ** 2, axis=2,
                                   dtype=np.float64))
            for local in range(tile_end-tile_start):
                global_indices = table.cand_index[shortlist[local]]
                order = np.lexsort((global_indices, exact[local]))[:k]
                idx16[tile_start+local] = shortlist[local, order]
                dist16[tile_start+local] = exact[local, order]
    in_E = dist16 <= float(tau)
    energy16 = 5.0 + table.cand_C_succ[idx16] + float(kappa) * dist16
    energy16 = np.where(in_E, energy16, np.inf).astype(np.float64, copy=False)
    E_size = in_E.sum(axis=1, dtype=np.int64)
    nearest_dist = dist16[:, 0].copy()
    return Result(idx16, dist16, in_E, energy16, E_size, nearest_dist)


def planner_decide(result_row: ResultRow, table: CandTable) -> tuple[str, int]:
    """Return the shared P mode and source/successor row selected by the spec."""
    positions = np.arange(len(result_row.idx16), dtype=np.int64)
    candidate_positions = result_row.idx16
    candidate_rows = table.cand_index[candidate_positions]
    if result_row.E_size >= 1:
        valid = positions[result_row.in_E]
        order = np.lexsort((candidate_rows[valid], result_row.dist16[valid],
                            result_row.energy16[valid]))
        chosen = int(valid[order[0]])
        return "E", int(table.cand_succ_index[candidate_positions[chosen]])
    if table.kappa is None:
        raise ValueError("CandTable.kappa must be set before planner selection")
    score = float(table.kappa) * result_row.dist16 + table.cand_C_self[candidate_positions]
    order = np.lexsort((candidate_rows, result_row.dist16, score))
    chosen = int(order[0])
    return "return", int(candidate_rows[chosen])


def same_query(a: Result, b: Result) -> dict[str, int]:
    return {name: int(np.count_nonzero(getattr(a, name) != getattr(b, name)))
            for name in ("idx16", "in_E", "energy16")}
