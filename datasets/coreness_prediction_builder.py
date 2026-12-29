"""Build causal node-level samples and tensors for coreness prediction."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from datasets.baseline_split import training_boundaries
from methods import DEFAULT_BETA
from methods.t_ppr import TemporalPPR
from methods.h_index_representation import structure_distribution_table
from methods.tcs_representation import TCSStreamingIndex


DEFAULT_CORE_HISTORY = 5
STRUCTURE_TIME_REFERENCE = "current_observed_snapshot"


@dataclass(frozen=True)
class CorenessSample:
    """Predict one node's coreness in the snapshot after ``time``."""

    node: int
    time: int
    label: int


class CurrentSnapshotStructureFeatureTable:
    """Read-only model structures from one current observed snapshot only."""

    def __init__(self, values):
        self.values = values.view()
        self.values.flags.writeable = False

    def clear(self):
        self.values = np.empty((0, self.values.shape[1]), dtype=np.float32)

    def __len__(self):
        return len(self.values)


class CoreHistoryRing:
    """Keep recent observed cores aligned to the shared, sorted node index."""

    def __init__(self, node_ids, kmax, lookback):
        if lookback <= 0:
            raise ValueError("lookback must be positive")
        self.lookback = lookback
        self.current_time = -1
        self._node_ids = node_ids
        self._kmax = kmax
        self._values = np.zeros((lookback, len(node_ids)), dtype=np.int64)
        # T-PPR indexes edge endpoints; isolated nodes still have core tokens.
        self._isolates = [{} for _ in range(lookback)]

    def _rows(self, nodes):
        rows = np.searchsorted(self._node_ids, nodes)
        found = rows < len(self._node_ids)
        found[found] &= self._node_ids[rows[found]] == nodes[found]
        return rows, found

    def advance_to(self, snapshots, t):
        if t < self.current_time:
            raise ValueError("core history cannot move backwards")
        # On a cold start, cache restore or jump, only build the required window.
        start = max(self.current_time + 1, t - self.lookback + 1)
        for step in range(start, t + 1):
            cores = snapshots[step]["core_dict"]
            ids = np.fromiter(cores, dtype=np.int64, count=len(cores))
            values = np.fromiter(cores.values(), dtype=np.int64, count=len(cores))
            if np.any(values < 0) or np.any(values > self._kmax):
                raise ValueError("snapshot coreness is outside [0, kmax]")
            rows, found = self._rows(ids)
            slot = step % self.lookback
            row = self._values[slot]
            row.fill(0)
            row[rows[found]] = values[found]
            self._isolates[slot] = dict(zip(ids[~found], values[~found])) if not found.all() else {}
            self.current_time = step

    def fill(self, nodes, out):
        """Fill a zero-initialized output in newest-to-oldest order."""
        width = min(self.lookback, self.current_time + 1)
        if not width or not len(nodes):
            return
        slots = (self.current_time - np.arange(width)) % self.lookback
        rows, found = self._rows(nodes)
        if found.all():
            out[:, :width] = self._values[slots[:, None], rows].T
        else:
            out[found, :width] = self._values[slots[:, None], rows[found]].T
            missing = nodes[~found]
            for lag, slot in enumerate(slots):
                extra = self._isolates[slot]
                if extra:
                    out[~found, lag] = [extra.get(node, 0) for node in missing]


@njit(cache=True, nogil=True)
def _structure_row_indices(known, neighbors, mask):
    rows = {}
    for position in range(len(known)):
        rows[known[position]] = position + 2
    indices = np.zeros(mask.shape, dtype=np.int32)
    for row in range(mask.shape[0]):
        for column in range(mask.shape[1]):
            if mask[row, column]:
                indices[row, column] = rows.get(neighbors[row, column], 1)
    return indices


def warmup_structure_row_index():
    _structure_row_indices(np.empty(0, dtype=np.int64),
                           np.empty((0, 0), dtype=np.int64),
                           np.empty((0, 0), dtype=np.bool_))


def _current_structure_table(temporal_ppr, order, hmax, t, influences):
    """Map selected neighbor IDs to G_t, never to their T-PPR event times."""
    snapshot = temporal_ppr.snapshots[t]
    cached, node_ids = structure_distribution_table(snapshot, hmax, order)
    known = np.asarray(node_ids, dtype=np.int64)
    if len(known) + 1 > np.iinfo(np.int32).max:
        raise OverflowError("current structure table exceeds int32 indexing")
    values = np.zeros((len(known) + 2, order * (hmax + 1)), dtype=np.float32)
    # Row 0: invalid slot. Row 1: a selected node absent from G_t; its
    # closed neighborhood is itself with zero h-index/core in each group.
    values[1, ::hmax + 1] = 1.0
    values[2:] = cached["values"]
    indices = _structure_row_indices(known, influences["nodes"], influences["mask"])
    return indices, CurrentSnapshotStructureFeatureTable(values)


def _sample_by_current_coreness(nodes, current_core, limit, seed):
    """Causally stratify nodes using only their coreness in G_t."""
    groups = {}
    for node in nodes:
        groups.setdefault(int(current_core.get(node, 0)), []).append(node)
    rng = np.random.RandomState(seed)
    shuffled_groups = {}
    for coreness, values in groups.items():
        group = np.asarray(values, dtype=np.int64)
        rng.shuffle(group)
        shuffled_groups[coreness] = group

    selected = []
    positions = {coreness: 0 for coreness in shuffled_groups}
    group_order = sorted(shuffled_groups, reverse=True)
    while len(selected) < limit:
        added = False
        for coreness in group_order:
            position = positions[coreness]
            group = shuffled_groups[coreness]
            if position < len(group):
                selected.append(int(group[position]))
                positions[coreness] += 1
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
    return np.array(sorted(selected), dtype=np.int64)


def prediction_time_splits(snapshot_count, train_ratio=0.7, val_ratio=0.15):
    """Split by current time t, with each label taken from snapshot t+1."""
    if snapshot_count < 4:
        raise ValueError("coreness prediction requires at least four snapshots")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1")

    if (train_ratio, val_ratio) == (0.7, 0.15):
        train_end, fit_end = training_boundaries(snapshot_count)
    else:
        train_end = int(snapshot_count * train_ratio) - 1
        fit_end = int(snapshot_count * (train_ratio + val_ratio))
        if not 1 <= train_end < fit_end < snapshot_count - 1:
            raise ValueError("not enough snapshots for nonempty train/val/test splits")

    return {
        "train": list(range(train_end)),
        "val": list(range(train_end, fit_end)),
        "test": list(range(fit_end, snapshot_count - 1)),
    }


def prediction_split_config(snapshot_count, train_ratio=0.7, val_ratio=0.15):
    """Record the actual query-time boundaries used to prepare Ours samples."""
    times = prediction_time_splits(snapshot_count, train_ratio, val_ratio)
    train_end_t = times["val"][0]
    fit_end_t = times["test"][0]
    if (train_ratio, val_ratio) == (0.7, 0.15):
        split_rule = "snapshot_70_15_15_current_query_v1"
    else:
        split_rule = "custom_snapshot_split_v1"
    return {
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "split_rule": split_rule,
        "snapshot_count": snapshot_count,
        "train_end_t": train_end_t,
        "fit_end_t": fit_end_t,
        "first_test_target_t": fit_end_t + 1,
    }


def build_coreness_samples(
    snapshots,
    train_ratio=0.7,
    val_ratio=0.15,
    max_nodes_per_time=None,
    seed=42,
    *,
    include_test=True,
):
    """Build ``(u, t) -> c_(t+1)(u)`` samples without future-node leakage.

    Candidate nodes are those observed at least once through ``G_t``. Nodes
    appearing for the first time in ``G_(t+1)`` are deliberately excluded
    because they are not available to a causal predictor at time ``t``.
    """
    if max_nodes_per_time is not None:
        if not isinstance(max_nodes_per_time, int):
            raise TypeError("max_nodes_per_time must be an integer or None")
        if max_nodes_per_time <= 0:
            raise ValueError("max_nodes_per_time must be positive")

    times_by_split = prediction_time_splits(
        len(snapshots), train_ratio=train_ratio, val_ratio=val_ratio
    )
    if not include_test:
        del times_by_split["test"]
    split_by_time = {
        time: split
        for split, times in times_by_split.items()
        for time in times
    }
    samples = {split: [] for split in times_by_split}
    observed_nodes = set()

    for time, split in split_by_time.items():
        observed_nodes.update(snapshots[time]["core_dict"])
        candidates = np.array(sorted(observed_nodes), dtype=np.int64)
        if max_nodes_per_time is not None and len(candidates) > max_nodes_per_time:
            candidates = _sample_by_current_coreness(
                candidates,
                snapshots[time]["core_dict"],
                max_nodes_per_time,
                seed + time,
            )

        next_core = snapshots[time + 1]["core_dict"]
        samples[split].extend(
            CorenessSample(
                node=int(node),
                time=time,
                label=int(next_core.get(int(node), 0)),
            )
            for node in candidates
        )
    return samples


def add_core_history_tokens(
    arrays, snapshots, kmax, lookback=DEFAULT_CORE_HISTORY
):
    """Batch sample history by time, preserving order and duplicate samples."""
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    nodes = arrays.get("nodes")
    times = arrays.get("times")
    if nodes is None or times is None or len(nodes) != len(times):
        raise ValueError("arrays must contain aligned nodes and times")
    nodes, times = np.asarray(nodes, dtype=np.int64), np.asarray(times, dtype=np.int64)
    history = np.zeros((len(nodes), lookback), dtype=np.int64)
    if len(nodes):
        order = np.argsort(times, kind="stable")
        times_sorted = times[order]
        cuts = np.flatnonzero(times_sorted[1:] != times_sorted[:-1]) + 1
        for rows in np.split(order, cuts):
            t = int(times[rows[0]])
            unique_nodes, inverse = np.unique(nodes[rows], return_inverse=True)
            history[rows] = _core_history_for_nodes(snapshots, unique_nodes, t, kmax, lookback)[inverse]
    arrays["core_history"] = history
    return arrays


def _core_history_for_nodes(snapshots, nodes, t, kmax, lookback):
    """Scatter recent cores into sorted, unique node rows and zero-fill gaps."""
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    history = np.zeros((len(nodes), lookback), dtype=np.int64)
    if not len(nodes):
        return history
    for lag, step in enumerate(range(t, max(-1, t - lookback), -1)):
        cores = snapshots[step]["core_dict"]
        ids = np.fromiter(cores, dtype=np.int64, count=len(cores))
        positions = np.searchsorted(nodes, ids)
        found = positions < len(nodes)
        found[found] &= nodes[positions[found]] == ids[found]
        values = np.fromiter(cores.values(), dtype=np.int64, count=len(cores))[found]
        if np.any(values < 0) or np.any(values > kmax):
            raise ValueError("snapshot coreness is outside [0, kmax]")
        history[positions[found], lag] = values
    return history


def _empty_indexed_feature_arrays(sample_count, kmax, top_l,
                                  lookback=DEFAULT_CORE_HISTORY):
    return {
        "temporal": np.zeros((sample_count, kmax), dtype=np.float32),
        "core_history": np.zeros((sample_count, lookback), dtype=np.int64),
        "structure_indices": np.zeros(
            (sample_count, top_l), dtype=np.int32
        ),
        "time_deltas": np.zeros((sample_count, top_l), dtype=np.float32),
        "weights": np.zeros((sample_count, top_l), dtype=np.float32),
        "mask": np.zeros((sample_count, top_l), dtype=np.bool_),
        "labels": np.zeros(sample_count, dtype=np.int64),
        "nodes": np.zeros(sample_count, dtype=np.int64),
        "times": np.zeros(sample_count, dtype=np.int64),
    }


def prepare_feature_arrays_by_split(
    snapshots,
    samples_by_split,
    kmax,
    hmax,
    top_l=20,
    internal_top_k=80,
    order=4,
    t_ppr_alpha=0.3,
    t_ppr_beta=DEFAULT_BETA,
    min_probability=1e-8,
    progress=None,
    structure_table_path=None,
    recompute_structures=False,
    core_lookback=DEFAULT_CORE_HISTORY,
):
    """Build indexed split features with one incremental T-PPR scan.

    The returned structure table is shared by every split. Each sample stores
    only Top-L row indices into that table, rather than its own copies of the
    corresponding structure vectors. Row zero is reserved for padded slots.
    """
    if not isinstance(top_l, int) or top_l <= 0:
        raise ValueError("top_l must be a positive integer")
    if not isinstance(internal_top_k, int) or internal_top_k < top_l:
        raise ValueError("internal_top_k must be an integer at least top_l")
    if kmax <= 0:
        raise ValueError("kmax must be positive")
    if hmax < 0:
        raise ValueError("hmax must be non-negative")
    structure_width = order * (hmax + 1)
    arrays_by_split = {}
    locations = defaultdict(list)
    queries_by_time = defaultdict(set)

    for split, samples in samples_by_split.items():
        arrays = _empty_indexed_feature_arrays(len(samples), kmax, top_l, lookback=core_lookback)
        arrays_by_split[split] = arrays
        for index, sample in enumerate(samples):
            arrays["labels"][index] = sample.label
            arrays["nodes"][index] = sample.node
            arrays["times"][index] = sample.time
            locations[(sample.node, sample.time)].append((split, index))
            queries_by_time[sample.time].add(sample.node)
        add_core_history_tokens(arrays, snapshots, kmax, lookback=core_lookback)

    tcs_index = TCSStreamingIndex(snapshots, kmax=kmax, beta=t_ppr_beta)
    for time in sorted(queries_by_time):
        tcs_index.advance_to(time)
        nodes = sorted(queries_by_time[time])
        representations = tcs_index.representations(nodes).astype(
            np.float32, copy=False
        )
        for node, representation in zip(nodes, representations):
            for split, index in locations[(node, time)]:
                arrays_by_split[split]["temporal"][index] = representation

    total = sum(len(samples) for samples in samples_by_split.values())
    done = 0
    structure_indices = {}
    structure_keys = [None]
    t_ppr = TemporalPPR(snapshots, alpha=t_ppr_alpha, beta=t_ppr_beta)
    for node, time, influences in t_ppr.incremental_top_neighbors(
        queries_by_time,
        top_l=top_l,
        internal_top_k=internal_top_k,
        min_score=min_probability,
    ):
        for split, index in locations[(node, time)]:
            arrays = arrays_by_split[split]
            for position, influence in enumerate(influences):
                structure_key = (influence.node, time)
                structure_index = structure_indices.get(structure_key)
                if structure_index is None:
                    structure_index = len(structure_keys)
                    if structure_index > np.iinfo(np.int32).max:
                        raise OverflowError(
                            "the global structure table exceeds int32 indexing"
                        )
                    structure_indices[structure_key] = structure_index
                    structure_keys.append(structure_key)
                arrays["structure_indices"][index, position] = structure_index
                arrays["time_deltas"][index, position] = (
                    time - influence.time
                )
                arrays["weights"][index, position] = influence.weight
                arrays["mask"][index, position] = True

            done += 1
            if progress is not None:
                progress(done, total)

    del locations, queries_by_time, structure_indices
    table_shape = (len(structure_keys), structure_width)
    if structure_table_path is None:
        structure_table = np.empty(table_shape, dtype=np.float32)
    else:
        structure_table_path = Path(structure_table_path)
        structure_table_path.parent.mkdir(parents=True, exist_ok=True)
        structure_table = np.lib.format.open_memmap(
            structure_table_path,
            mode="w+",
            dtype=np.float32,
            shape=table_shape,
        )
    structure_table[0] = 0.0
    absent_structure = np.zeros(structure_width, dtype=np.float32)
    absent_structure[::hmax + 1] = 1.0
    current_time = None
    cached_rows = cached_values = None
    for structure_index, structure_key in enumerate(
        structure_keys[1:], start=1
    ):
        node, time = structure_key
        if time != current_time:
            cached, _ = structure_distribution_table(
                snapshots[time], hmax, order, recompute=recompute_structures,
            )
            cached_rows = cached["node_rows"]
            cached_values = cached["values"]
            current_time = time
        row = cached_rows.get(node)
        structure_table[structure_index] = (
            cached_values[row] if row is not None else absent_structure
        )
    if isinstance(structure_table, np.memmap):
        structure_table.flush()
    return arrays_by_split, structure_table


def prepare_inference_feature_table(
    snapshots,
    nodes,
    t,
    kmax,
    hmax,
    t_ppr_index,
    tcs_index,
    order=4,
    *,
    core_history,
):
    """Materialize every requested node's indexed model input at one time.

    The returned node rows are sorted and contain only compact indices into one
    shared structure table. Community queries can therefore gather rows without
    recomputing TCS, T-PPR Top-L, or structural representations.
    """
    if not isinstance(t, int) or t < 0 or t >= len(snapshots):
        raise IndexError("t is outside the snapshot range")
    if t_ppr_index.current_time != t:
        raise ValueError("t_ppr_index must be advanced exactly to t")
    if tcs_index.current_time != t:
        raise ValueError("tcs_index must be advanced exactly to t")
    if core_history.current_time != t:
        raise ValueError("core history must be advanced exactly to t")
    if kmax <= 0:
        raise ValueError("kmax must be positive")
    if hmax < 0:
        raise ValueError("hmax must be non-negative")

    nodes = np.asarray(sorted(set(nodes)), dtype=np.int64)
    top_l = t_ppr_index.top_l
    arrays = _empty_indexed_feature_arrays(
        len(nodes), kmax, top_l, lookback=core_history.lookback
    )
    arrays["nodes"] = nodes
    arrays["times"].fill(t)
    core_history.fill(nodes, arrays["core_history"])
    if len(nodes):
        arrays["temporal"][:] = tcs_index.representations(nodes).astype(
            np.float32, copy=False
        )

    influences = t_ppr_index.top_neighbor_arrays(nodes)
    mask = influences["mask"]
    arrays["structure_indices"], structure_table = _current_structure_table(
        t_ppr_index.temporal_ppr, order, hmax, t, influences
    )
    np.subtract(
        t, influences["times"].astype(np.int64),
        out=arrays["time_deltas"], where=mask, casting="unsafe",
    )
    arrays["weights"][:] = influences["weights"]
    arrays["mask"][:] = mask

    return arrays, structure_table
