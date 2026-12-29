"""Snapshot-level Temporal Personalized PageRank (T-PPR).

The original T-PPR process is defined on continuous interaction events. This
project works with graph snapshots, so a temporal node is represented as
``(node, snapshot_index)`` and every edge in ``G_t`` is treated as an
interaction at index ``t``. Walks always move to a strictly older snapshot,
which keeps the temporal transition graph acyclic and prevents future leakage.
"""

from array import array
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange
from scipy.sparse import csr_matrix

from datasets.snapshot_topology import snapshot_csr
from methods import DEFAULT_BETA


_MAX_WORKER_HASH_CAPACITY = 1 << 16


@dataclass(frozen=True)
class TemporalInfluence:
    """One selected temporal node and its T-PPR attention weight."""

    node: int
    time: int
    score: float
    weight: float


@njit(inline="always")
def _insert_temporal_candidate(
    occupied, count, hash_nodes, hash_times, hash_scores, node, time, score
):
    """Insert or aggregate one ``(node, time)`` candidate."""
    mask = len(hash_times) - 1
    slot = (node * 1000003 + time) & mask
    while True:
        if hash_times[slot] == -1:
            hash_nodes[slot] = node
            hash_times[slot] = time
            hash_scores[slot] = score
            occupied[count] = slot
            return count + 1
        if hash_nodes[slot] == node and hash_times[slot] == time:
            hash_scores[slot] += score
            return count
        slot = (slot + 1) & mask


@njit(inline="always")
def _is_better_candidate(
    score, time, node, ranked_score, ranked_time, ranked_node
):
    """Apply the deterministic T-PPR ranking order."""
    if score != ranked_score:
        return score > ranked_score
    if time != ranked_time:
        return time > ranked_time
    return node < ranked_node


@njit(cache=True, nogil=True, parallel=True)
def _update_source_rows(
    active_rows,
    adjacency_offsets,
    neighbor_rows,
    all_nodes,
    state_nodes,
    state_times,
    state_scores,
    state_lengths,
    norms,
    last_times,
    snapshot_time,
    alpha,
    beta,
    min_score,
    workers,
    output_nodes,
    output_times,
    output_scores,
    output_lengths,
    output_norms,
):
    """Update active sources independently from the preceding state."""
    width = state_nodes.shape[1]
    max_degree = np.max(adjacency_offsets[1:] - adjacency_offsets[:-1])
    max_entries = width + max_degree * (1 + width)
    worker_capacity = 1
    while worker_capacity < min(2 * max_entries, _MAX_WORKER_HASH_CAPACITY):
        worker_capacity *= 2
    worker_nodes = np.empty((workers, worker_capacity), dtype=np.int64)
    worker_times = np.full((workers, worker_capacity), -1, dtype=np.int32)
    worker_scores = np.empty((workers, worker_capacity), dtype=np.float32)
    worker_occupied = np.empty((workers, worker_capacity // 2), dtype=np.int64)

    for source_position in prange(len(active_rows)):
        source_row = active_rows[source_position]
        edge_start = adjacency_offsets[source_position]
        edge_end = adjacency_offsets[source_position + 1]
        degree = edge_end - edge_start
        history_norm = norms[source_row]
        if history_norm > 0.0:
            # Inactive snapshots leave normalized scores unchanged, but age their mass.
            elapsed = snapshot_time - last_times[source_row]
            decay = beta if elapsed == 1 else np.float32(beta ** elapsed)
            history_norm *= decay
        new_norm = history_norm + np.float32(degree)
        output_norms[source_position] = new_norm

        candidate_count = state_lengths[source_row]
        candidate_count += degree
        for edge_position in range(edge_start, edge_end):
            candidate_count += state_lengths[neighbor_rows[edge_position]]

        hash_capacity = 1
        while hash_capacity < 2 * candidate_count:
            hash_capacity *= 2
        if hash_capacity <= worker_capacity:
            worker = get_thread_id()
            hash_nodes = worker_nodes[worker, :hash_capacity]
            hash_times = worker_times[worker, :hash_capacity]
            hash_scores = worker_scores[worker, :hash_capacity]
            occupied = worker_occupied[worker]
        else:
            # A large hub should not enlarge every worker's workspace.
            hash_nodes = np.empty(hash_capacity, dtype=np.int64)
            hash_times = np.full(hash_capacity, -1, dtype=np.int32)
            hash_scores = np.empty(hash_capacity, dtype=np.float32)
            occupied = np.empty(candidate_count, dtype=np.int64)
        count = 0

        if history_norm > 0.0:
            old_scale = history_norm / new_norm
            for position in range(state_lengths[source_row]):
                count = _insert_temporal_candidate(
                    occupied, count, hash_nodes,
                    hash_times,
                    hash_scores,
                    state_nodes[source_row, position],
                    state_times[source_row, position],
                    state_scores[source_row, position] * old_scale,
                )

        neighbor_scale = (np.float32(1.0) - alpha) / new_norm
        terminal_score = neighbor_scale * alpha
        for edge_position in range(edge_start, edge_end):
            neighbor_row = neighbor_rows[edge_position]
            count = _insert_temporal_candidate(
                occupied, count, hash_nodes,
                hash_times,
                hash_scores,
                all_nodes[neighbor_row],
                snapshot_time,
                terminal_score,
            )

        for edge_position in range(edge_start, edge_end):
            neighbor_row = neighbor_rows[edge_position]
            for position in range(state_lengths[neighbor_row]):
                count = _insert_temporal_candidate(
                    occupied, count, hash_nodes,
                    hash_times,
                    hash_scores,
                    state_nodes[neighbor_row, position],
                    state_times[neighbor_row, position],
                    state_scores[neighbor_row, position] * neighbor_scale,
                )

        ranked_length = 0
        for position in range(count):
            slot = occupied[position]
            candidate_time = hash_times[slot]
            # Clear only slots written by this source before reusing the buffer.
            hash_times[slot] = -1
            candidate_score = hash_scores[slot]
            if candidate_score <= min_score:
                continue
            candidate_node = hash_nodes[slot]
            insert_at = ranked_length
            if insert_at > width:
                insert_at = width
            while insert_at > 0 and _is_better_candidate(
                candidate_score,
                candidate_time,
                candidate_node,
                output_scores[source_position, insert_at - 1],
                output_times[source_position, insert_at - 1],
                output_nodes[source_position, insert_at - 1],
            ):
                insert_at -= 1
            if insert_at >= width:
                continue

            move_from = ranked_length
            if move_from >= width:
                move_from = width - 1
            while move_from > insert_at:
                output_nodes[source_position, move_from] = output_nodes[
                    source_position, move_from - 1
                ]
                output_times[source_position, move_from] = output_times[
                    source_position, move_from - 1
                ]
                output_scores[source_position, move_from] = output_scores[
                    source_position, move_from - 1
                ]
                move_from -= 1
            output_nodes[source_position, insert_at] = candidate_node
            output_times[source_position, insert_at] = candidate_time
            output_scores[source_position, insert_at] = candidate_score
            if ranked_length < width:
                ranked_length += 1
        output_lengths[source_position] = ranked_length


class _TopLHistory:
    """Store Top-L versions for active rows only, grouped by snapshot."""

    def __init__(self, top_l):
        self.top_l = top_l
        self.batches = {}
        self.row_times = {}

    def record(self, time, rows, nodes, times, scores, lengths):
        if nodes.shape[1] != self.top_l:
            # Drop the extra internal states when the update width exceeds L.
            nodes = nodes[:, :self.top_l].copy()
            times = times[:, :self.top_l].copy()
            scores = scores[:, :self.top_l].copy()
            lengths = np.minimum(lengths, self.top_l)
        self.batches[time] = (rows, nodes, times, scores, lengths)
        for row in rows:
            row = int(row)
            updates = self.row_times.get(row)
            if updates is None:
                updates = self.row_times[row] = array("i")
            updates.append(time)

    def row_at(self, row, time, limit):
        updates = self.row_times.get(row)
        position = bisect_right(updates, time) if updates is not None else 0
        if position == 0:
            return None
        rows, nodes, times, scores, lengths = self.batches[updates[position - 1]]
        position = int(np.searchsorted(rows, row))
        length = min(int(lengths[position]), limit)
        return nodes[position, :length], times[position, :length], scores[position, :length]

    def cache_arrays(self):
        arrays = {"t_ppr_history_snapshots": np.fromiter(self.batches, dtype=np.int32)}
        for time, batch in self.batches.items():
            for name, values in zip(("rows", "nodes", "times", "scores", "lengths"), batch):
                arrays[f"t_ppr_history_{time}_{name}"] = values
        return arrays

    @classmethod
    def from_cache(cls, cached, top_l, node_count, cache_time):
        history = cls(top_l)
        snapshots = cached["t_ppr_history_snapshots"]
        if (
            snapshots.ndim != 1 or snapshots.dtype != np.int32
            or np.any(snapshots < 0) or np.any(snapshots > cache_time)
            or np.any(snapshots[1:] <= snapshots[:-1])
        ):
            raise ValueError("invalid T-PPR history snapshot index")
        for time in snapshots:
            batch = tuple(
                cached[f"t_ppr_history_{time}_{name}"]
                for name in ("rows", "nodes", "times", "scores", "lengths")
            )
            rows, nodes, times, scores, lengths = batch
            if rows.ndim != 1 or rows.dtype != np.int64 or not len(rows):
                raise ValueError("invalid T-PPR history row index")
            shape = (len(rows), top_l)
            if (
                rows[0] < 0 or rows[-1] >= node_count
                or np.any(rows[1:] <= rows[:-1])
                or nodes.shape != shape or nodes.dtype != np.int64
                or times.shape != shape or times.dtype != np.int32
                or scores.shape != shape or scores.dtype != np.float32
                or lengths.shape != rows.shape or lengths.dtype != np.int32
                or np.any(lengths < 0) or np.any(lengths > top_l)
            ):
                raise ValueError("invalid T-PPR history rows")
            history.record(int(time), *batch)
        return history


class TemporalPPRStreamingIndex:
    """Maintain approximate T-PPR state while advancing through snapshots."""

    def __init__(self, temporal_ppr, top_l=20, internal_top_k=20,
                 min_score=0.0, *, retain_history=False):
        if not isinstance(top_l, int) or top_l <= 0:
            raise ValueError("top_l must be a positive integer")
        if not isinstance(internal_top_k, int) or internal_top_k <= 0:
            raise ValueError("internal_top_k must be a positive integer")
        if internal_top_k < top_l:
            raise ValueError("internal_top_k must be at least top_l")
        if min_score < 0.0:
            raise ValueError("min_score must be non-negative")
        self.temporal_ppr = temporal_ppr
        self.top_l = top_l
        self.internal_top_k = internal_top_k
        self.min_score = float(min_score)
        self.current_time = -1
        self._nodes = np.asarray(
            temporal_ppr.node_ids,
            dtype=np.int64,
        )
        shape = (len(self._nodes), self.internal_top_k)
        self._state_nodes = np.zeros(shape, dtype=np.int64)
        self._state_times = np.full(shape, -1, dtype=np.int32)
        self._state_scores = np.zeros(shape, dtype=np.float32)
        self._state_lengths = np.zeros(len(self._nodes), dtype=np.int32)
        self._norms = np.zeros(len(self._nodes), dtype=np.float32)
        self._last_times = np.full(len(self._nodes), -1, dtype=np.int32)
        self._history = _TopLHistory(top_l) if retain_history else None

    def _rows_for_nodes(self, nodes):
        """Map graph node IDs to rows in the fixed-width state arrays."""
        nodes = np.asarray(nodes, dtype=np.int64)
        if not len(nodes):
            return np.empty(0, dtype=np.int64)
        rows = np.searchsorted(self._nodes, nodes)
        if np.any(rows >= len(self._nodes)):
            raise KeyError("T-PPR node is missing from the static node index")
        if not np.array_equal(self._nodes[rows], nodes):
            raise KeyError("T-PPR node is missing from the static node index")
        return rows

    def _topology_rows(self, topology):
        node_ids, offsets, neighbors = topology
        if not len(neighbors):
            return None
        active = offsets[1:] > offsets[:-1]
        active_rows = self._rows_for_nodes(np.asarray(node_ids, dtype=np.int64)[active])
        rows = np.empty(len(node_ids), dtype=np.int64)
        rows[active] = active_rows
        # Restore the original node-ID neighbor order before summing float32 scores.
        graph = csr_matrix((np.ones(len(neighbors), dtype=np.bool_), rows[neighbors], offsets),
                           shape=(len(node_ids), len(self._nodes)))
        if np.any(active_rows[1:] < active_rows[:-1]):
            order = np.argsort(active_rows)
            active_rows = active_rows[order]
            graph = graph[np.flatnonzero(active)[order]]
            active_offsets = graph.indptr.astype(np.int64, copy=False)
        else:
            active_offsets = np.r_[offsets[:-1][active], offsets[-1]]
        graph.sort_indices()
        return active_rows, active_offsets, graph.indices.astype(np.int64, copy=False)

    def _advance_snapshot(self, snapshot_time, topology):
        rows = self._topology_rows(topology)
        if rows is None:
            return
        active_rows, adjacency_offsets, neighbor_rows = rows
        output_shape = (len(active_rows), self.internal_top_k)
        output_nodes = np.zeros(output_shape, dtype=np.int64)
        output_times = np.full(output_shape, -1, dtype=np.int32)
        output_scores = np.zeros(output_shape, dtype=np.float32)
        output_lengths = np.zeros(len(active_rows), dtype=np.int32)
        output_norms = np.zeros(len(active_rows), dtype=np.float32)

        # The kernel reads only the preceding global state. Each worker writes
        # one private output row, so same-snapshot updates cannot leak between
        # neighboring sources.
        _update_source_rows(
            active_rows,
            adjacency_offsets,
            neighbor_rows,
            self._nodes,
            self._state_nodes,
            self._state_times,
            self._state_scores,
            self._state_lengths,
            self._norms,
            self._last_times,
            snapshot_time,
            np.float32(self.temporal_ppr.alpha),
            np.float32(self.temporal_ppr.beta),
            np.float32(self.min_score),
            get_num_threads(),
            output_nodes,
            output_times,
            output_scores,
            output_lengths,
            output_norms,
        )
        self._state_nodes[active_rows] = output_nodes
        self._state_times[active_rows] = output_times
        self._state_scores[active_rows] = output_scores
        self._state_lengths[active_rows] = output_lengths
        self._norms[active_rows] = output_norms
        self._last_times[active_rows] = snapshot_time
        if self._history is not None:
            self._history.record(
                snapshot_time, active_rows, output_nodes, output_times,
                output_scores, output_lengths,
            )

    def advance_to(self, time, *, topology=None):
        """Advance to ``time``, optionally reusing that snapshot's CSR."""
        if not isinstance(time, int):
            raise TypeError("time must be an integer snapshot index")
        if time < 0:
            raise IndexError("time must be non-negative")
        if time < self.current_time:
            raise ValueError("a streaming T-PPR index cannot move backwards")
        if time >= len(self.temporal_ppr.snapshots):
            raise IndexError(
                "time must be in [0, {}]".format(
                    len(self.temporal_ppr.snapshots) - 1
                )
            )

        for snapshot_time in range(self.current_time + 1, time + 1):
            observed = topology if snapshot_time == time else None
            if observed is None:
                snapshot = self.temporal_ppr.snapshots[snapshot_time]
                observed = snapshot_csr(snapshot["edge_list"], ())
            self._advance_snapshot(snapshot_time, observed)
            self.current_time = snapshot_time
        return self

    def top_neighbor_arrays(self, nodes, top_l=None):
        """Read Top-L rows in bulk without creating TemporalInfluence objects.

        Return independent arrays, preserving requested order and duplicates.
        Missing nodes and padding have mask=False and zero values. Normalize
        equal-length groups over exactly the stored prefix, matching the scalar
        summation order even for partially filled rows.
        """
        limit = self.top_l if top_l is None else top_l
        if not isinstance(limit, int) or not 0 < limit <= self.internal_top_k:
            raise ValueError("top_l must be positive and at most internal_top_k")
        if self.current_time < 0:
            raise RuntimeError("advance_to must be called before querying")
        nodes = np.asarray(nodes, dtype=np.int64)
        if nodes.ndim != 1:
            raise ValueError("nodes must be a one-dimensional array")
        shape = (len(nodes), limit)
        result = {
            "nodes": np.zeros(shape, dtype=np.int64),
            "times": np.zeros(shape, dtype=np.int32),
            "scores": np.zeros(shape, dtype=np.float32),
            "weights": np.zeros(shape, dtype=np.float32),
            "mask": np.zeros(shape, dtype=np.bool_),
        }
        if not len(nodes) or not len(self._nodes):
            return result
        rows = np.searchsorted(self._nodes, nodes)
        found = rows < len(self._nodes)
        found[found] &= self._nodes[rows[found]] == nodes[found]
        destinations = np.flatnonzero(found)
        source_rows = rows[found]
        lengths = np.minimum(self._state_lengths[source_rows], limit)
        result["nodes"][destinations] = self._state_nodes[source_rows, :limit]
        result["times"][destinations] = self._state_times[source_rows, :limit]
        result["scores"][destinations] = self._state_scores[source_rows, :limit]
        for length in np.unique(lengths):
            if length == 0:
                continue
            selected = destinations[lengths == length]
            scores = result["scores"][selected, :length]
            totals = scores.sum(axis=1)
            nonzero = totals != 0.0
            selected = selected[nonzero]
            result["weights"][selected, :length] = (
                scores[nonzero] / totals[nonzero, None]
            )
            result["mask"][selected, :length] = True
        invalid = ~result["mask"]
        for key in ("nodes", "times", "scores"):
            result[key][invalid] = 0
        return result

    def _read_time(self, time, limit):
        if self.current_time < 0:
            raise RuntimeError("advance_to must be called before querying")
        if time is None:
            return self.current_time
        if not isinstance(time, int):
            raise TypeError("time must be an integer snapshot index")
        if not 0 <= time <= self.current_time:
            raise IndexError("time must identify a processed snapshot")
        if time < self.current_time:
            if self._history is None:
                raise ValueError("historical Top-L retention is disabled")
            if limit > self.top_l:
                raise ValueError("historical rows contain at most top_l records")
        return time

    def _record_arrays(self, row, time, limit):
        if time < self.current_time:
            return self._history.row_at(row, time, limit)
        length = min(int(self._state_lengths[row]), limit)
        return (
            self._state_nodes[row, :length],
            self._state_times[row, :length],
            self._state_scores[row, :length],
        )

    def history_cache_arrays(self):
        """Return the arrays needed to persist all retained Top-L versions."""
        return self._history.cache_arrays()

    def restore_history_cache(self, cached, cache_time):
        """Restore retained Top-L versions from a streaming state checkpoint."""
        self._history = _TopLHistory.from_cache(
            cached, self.top_l, len(self._nodes), cache_time,
        )

    def top_neighbor_scores(self, nodes, top_l=None, *, time=None):
        """Merge raw Top-L scores by vertex, without objects or normalization.

        The caller owns the returned dictionaries. Record-order addition and
        zero-total handling match top_neighbors exactly. No query-set filtering
        is applied, so a time-local caller may reuse rows across queries.
        An explicit earlier time reads the archived row as of that snapshot.
        """
        limit = self.top_l if top_l is None else top_l
        if not isinstance(limit, int) or not 0 < limit <= self.internal_top_k:
            raise ValueError("top_l must be positive and at most internal_top_k")
        time = self._read_time(time, limit)
        nodes = np.asarray(nodes, dtype=np.int64)
        if nodes.ndim != 1:
            raise ValueError("nodes must be a one-dimensional array")
        rows = np.searchsorted(self._nodes, nodes)
        result = {}
        for node, row in zip(nodes, rows):
            node = int(node)
            scores = result[node] = {}
            if row >= len(self._nodes) or self._nodes[row] != node:
                continue
            records = self._record_arrays(row, time, limit)
            if records is None:
                continue
            candidates, _, raw_scores = records
            if not len(raw_scores) or float(raw_scores.sum()) == 0.0:
                continue
            for candidate, score in zip(candidates, raw_scores):
                candidate = int(candidate)
                scores[candidate] = scores.get(candidate, 0.0) + float(score)
        return result

    def top_neighbors(self, node, top_l=None, *, time=None):
        """Read the current Top-L or an archived Top-L as of `time`."""
        limit = self.top_l if top_l is None else top_l
        if not isinstance(limit, int) or not 0 < limit <= self.internal_top_k:
            raise ValueError("top_l must be positive and at most internal_top_k")
        time = self._read_time(time, limit)
        node = int(node)
        row = int(np.searchsorted(self._nodes, node))
        if row >= len(self._nodes) or self._nodes[row] != node:
            return ()
        records = self._record_arrays(row, time, limit)
        if records is None:
            return ()
        nodes, times, scores = records
        selected_total = scores.sum(dtype=np.float32)
        if selected_total == 0.0:
            return ()
        return tuple(
            TemporalInfluence(
                node=int(node),
                time=int(arrival_time),
                score=float(score),
                weight=float(score / selected_total),
            )
            for node, arrival_time, score in zip(nodes, times, scores)
        )


class TemporalPPR:
    """Build incremental Top-L T-PPR indexes for ordered snapshots."""

    def __init__(self, snapshots, alpha=0.3, beta=DEFAULT_BETA):
        if not isinstance(snapshots, Sequence):
            raise TypeError("snapshots must be an ordered sequence")
        if not snapshots:
            raise ValueError("snapshots must not be empty")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not 0.0 < beta < 1.0:
            raise ValueError("beta must be between 0 and 1")

        self.snapshots = snapshots
        self.alpha = float(alpha)
        self.beta = float(beta)
        # Disk stores provide stable row IDs without reading snapshot payloads.
        node_ids = getattr(snapshots, "node_ids", None)
        if node_ids is None:
            nodes = set()
            for snapshot in snapshots:
                for edge in snapshot["edge_list"]:
                    if edge[0] != edge[1]:
                        nodes.update(edge[:2])
            node_ids = sorted(nodes)
        self.node_ids = np.asarray(node_ids, dtype=np.int64)

    def incremental_top_neighbors(
        self,
        queries_by_time,
        top_l=20,
        internal_top_k=20,
        min_score=0.0,
    ):
        """Yield top-L answers while scanning snapshots exactly once.

        Old mass decays once per elapsed snapshot, including inactive steps.
        Edges in the current snapshot use the neighbor state from before that
        snapshot. Each node retains at most ``internal_top_k`` temporal states;
        returned answers are normalized over their first ``top_l`` entries.

        Args:
            queries_by_time: Mapping from snapshot index to source node IDs.
            top_l: Number of temporal nodes returned for each query.
            internal_top_k: Width of the persistent approximate T-PPR state.
            min_score: Discard maintained aggregate scores at or below this
                value after each snapshot update.

        Yields:
            ``(node, time, influences)`` in chronological query order.
        """
        if not isinstance(queries_by_time, Mapping):
            raise TypeError("queries_by_time must be a mapping")
        if not isinstance(top_l, int) or top_l <= 0:
            raise ValueError("top_l must be a positive integer")
        if not isinstance(internal_top_k, int) or internal_top_k <= 0:
            raise ValueError("internal_top_k must be a positive integer")
        if internal_top_k < top_l:
            raise ValueError("internal_top_k must be at least top_l")
        if min_score < 0.0:
            raise ValueError("min_score must be non-negative")

        normalized_queries = {}
        for time, nodes in queries_by_time.items():
            if not isinstance(time, int):
                raise TypeError("query times must be integers")
            if time < 0 or time >= len(self.snapshots):
                raise IndexError(
                    f"query time must be in [0, {len(self.snapshots) - 1}]"
                )
            normalized_queries[time] = tuple(sorted(set(nodes)))
        if not normalized_queries:
            return

        index = self.streaming_index(
            top_l=top_l,
            internal_top_k=internal_top_k,
            min_score=min_score,
        )
        last_query_time = max(normalized_queries)

        for time in range(last_query_time + 1):
            index.advance_to(time)
            for node in normalized_queries.get(time, ()):
                yield node, time, index.top_neighbors(node)

    def streaming_index(self, top_l=20, internal_top_k=20, min_score=0.0,
                        *, retain_history=False):
        """Return a causal index with optional retention of historical Top-L."""
        return TemporalPPRStreamingIndex(
            self,
            top_l=top_l,
            internal_top_k=internal_top_k,
            min_score=min_score,
            retain_history=retain_history,
        )
