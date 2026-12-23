"""Multi-order h-index features for the structural awareness module."""

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from numba import njit

from datasets.snapshot_topology import snapshot_csr


MAX_H_INDEX_ORDER = 3
DEFAULT_STRUCTURE_ORDER = MAX_H_INDEX_ORDER + 1
MAX_STRUCTURE_ORDER = 5
STRUCTURE_DISTRIBUTION_VERSION = 1
STRUCTURE_DISTRIBUTION_KEY = "structure_distributions"


def _cached_h_index_levels(snapshot, max_order):
    levels = snapshot.get("h_index_dicts")
    if isinstance(levels, Mapping) and all(
        isinstance(levels.get(order), Mapping) for order in range(1, max_order + 1)
    ):
        return levels
    return None


def has_structure_distributions(snapshot, cmax):
    """Validate a complete, fixed-width snapshot distribution table."""
    return validated_structure_distributions(snapshot, cmax) is not None


def validated_structure_distributions(snapshot, cmax, *, order=DEFAULT_STRUCTURE_ORDER):
    """Return the cache and sorted row IDs after one validation, or None.

    Callers constructing model inputs can reuse these local references instead
    of fetching the same cache and sorting the same node IDs a second time.
    """
    cached = snapshot.get(STRUCTURE_DISTRIBUTION_KEY)
    if not isinstance(cached, dict):
        return None
    rows = cached.get("node_rows")
    values = cached.get("values")
    if not (
        cached.get("version") == STRUCTURE_DISTRIBUTION_VERSION
        and cached.get("order") == order
        and cached.get("cmax") == cmax
        and isinstance(rows, dict)
        and isinstance(values, np.ndarray)
        and values.dtype in (np.dtype("float32"), np.dtype("float64"))
        and values.shape == (len(rows), order * (cmax + 1))
    ):
        return None
    nodes = sorted(snapshot["core_dict"])
    if len(rows) != len(nodes) or any(
        rows.get(node) != row for row, node in enumerate(nodes)
    ):
        return None
    return cached, nodes


def add_structure_distributions(snapshot, cmax, *, order=DEFAULT_STRUCTURE_ORDER, topology=None):
    """Precompute every node's requested distributions once, before inference.

    Compute and store the model-input float32 representation.
    """
    if not isinstance(cmax, int):
        raise TypeError("cmax must be an integer")
    if cmax < 0:
        raise ValueError("cmax must be non-negative")
    _validate_structure_order(order)
    cores = snapshot["core_dict"]
    nodes = sorted(cores)
    node_ids, offsets, neighbors = (snapshot_csr(snapshot["edge_list"], nodes)
                                   if topology is None else topology)
    cached = _cached_h_index_levels(snapshot, order - 1) if order > 1 else None
    if cached is None:
        levels = _compute_csr_h_index(offsets, neighbors, order - 1)
    else:
        levels = np.empty((order - 1, len(node_ids)), dtype=np.int64)
        for level in range(order - 1):
            levels[level] = _feature_buckets(cached[level + 1], node_ids, cmax)
    values = _csr_structure_distributions(
        offsets, neighbors, levels, _feature_buckets(cores, node_ids, cmax), len(nodes), cmax
    )
    snapshot[STRUCTURE_DISTRIBUTION_KEY] = {
        "version": STRUCTURE_DISTRIBUTION_VERSION,
        "order": order,
        "cmax": cmax,
        "node_rows": {node: row for row, node in enumerate(nodes)},
        "values": values,
    }


def structure_distribution_table(snapshot, cmax, order, *, recompute=False):
    """Return a matching table or materialize one from the observed graph."""
    if not recompute:
        validated = validated_structure_distributions(snapshot, cmax, order=order)
        if validated is not None:
            return validated
    working = {key: snapshot[key] for key in ("edge_list", "core_dict")}
    add_structure_distributions(working, cmax, order=order)
    table = working[STRUCTURE_DISTRIBUTION_KEY]
    return table, list(table["node_rows"])


def cached_structure_representation(snapshot, node, order, cmax):
    """Read a matching preprocessed row, or return None for legacy callers.

    A copy preserves the old API: modifying a returned feature cannot corrupt
    the snapshot cache. Custom widths/orders and absent nodes use the reference
    calculation instead of silently reading incompatible buckets.
    """
    cached = snapshot.get(STRUCTURE_DISTRIBUTION_KEY)
    if (
        not isinstance(cached, dict)
        or cached.get("version") != STRUCTURE_DISTRIBUTION_VERSION
        or cached.get("order") != order
        or cached.get("cmax") != cmax
    ):
        return None
    row = cached["node_rows"].get(node)
    if row is None:
        return None
    return cached["values"][row].copy()


def _feature_buckets(values, node_ids, cmax):
    return np.fromiter(
        (max(-1, min(int(values.get(node, 0)), cmax)) for node in node_ids),
        dtype=np.int64, count=len(node_ids),
    )


@njit(cache=True, nogil=True)
def _compute_csr_h_index(offsets, neighbors, max_order):
    size = len(offsets) - 1
    if max_order == 0:
        return np.empty((0, size), dtype=np.int64)
    levels = np.empty((max_order + 1, size), dtype=np.int64)
    max_degree = 0
    for row in range(size):
        degree = offsets[row + 1] - offsets[row]
        levels[0, row] = degree
        max_degree = max(max_degree, degree)

    counts = np.empty(max_degree + 1, dtype=np.int64)
    for order in range(1, max_order + 1):
        for row in range(size):
            start, end = offsets[row], offsets[row + 1]
            degree = end - start
            counts[:degree + 1] = 0
            for index in range(start, end):
                counts[min(levels[order - 1, neighbors[index]], degree)] += 1
            at_least = 0
            for candidate in range(degree, -1, -1):
                at_least += counts[candidate]
                if at_least >= candidate:
                    levels[order, row] = candidate
                    break
    return levels[1:]


@njit(cache=True, nogil=True)
def _csr_structure_distributions(offsets, neighbors, levels, cores, row_count, cmax):
    width = cmax + 1
    core_order = len(levels)
    values = np.zeros((row_count, (core_order + 1) * width), dtype=np.float32)
    for row in range(row_count):
        start, end = offsets[row], offsets[row + 1]
        neighborhood_size = np.float32(end - start + 1)
        for order in range(core_order + 1):
            features = cores if order == core_order else levels[order]
            block = order * width
            value = features[row]
            if value < 0:
                raise ValueError("structural feature values must be non-negative")
            values[row, block + min(value, cmax)] = 1
            for index in range(start, end):
                value = features[neighbors[index]]
                if value < 0:
                    raise ValueError("structural feature values must be non-negative")
                values[row, block + min(value, cmax)] += 1
            for column in range(block, block + width):
                values[row, column] /= neighborhood_size
    return values


def compute_h_index_levels(edge_list, nodes, max_order=MAX_H_INDEX_ORDER):
    """Compute snapshot-wide h-index values from order 1 through max_order.

    Order zero is the node degree. Every higher order applies the h-index to
    the previous-order values of the node's current neighbors.
    """
    if not isinstance(max_order, int):
        raise TypeError("max_order must be an integer")
    if max_order < 0:
        raise ValueError("max_order must be non-negative")
    if not isinstance(nodes, Iterable):
        raise TypeError("nodes must be iterable")
    node_ids, offsets, neighbors = snapshot_csr(edge_list, nodes)
    levels = _compute_csr_h_index(offsets, neighbors, max_order)
    return {order: dict(zip(node_ids, row.tolist())) for order, row in enumerate(levels, 1)}


def _validate_structure_order(order):
    if not isinstance(order, int):
        raise TypeError("order must be an integer")
    if not 1 <= order <= MAX_STRUCTURE_ORDER:
        raise ValueError(f"order must be in [1, {MAX_STRUCTURE_ORDER}]")


def structure_representation(snapshots, u, t, order, cmax, adjacency=None):
    """Return the fixed-width structural representation S_t(u).

    The first ``order - 1`` blocks are closed-neighborhood distributions for
    h-index orders 1 through ``order - 1``. The last block is the corresponding
    distribution of current coreness. Every block uses exact buckets 0 through
    ``cmax - 1`` plus one overflow bucket for values greater than or equal to
    ``cmax``. Its width is therefore ``cmax + 1``.
    """
    if not isinstance(snapshots, Sequence):
        raise TypeError("snapshots must be an ordered sequence")
    if not isinstance(t, int):
        raise TypeError("t must be an integer snapshot index")
    if t < 0 or t >= len(snapshots):
        raise IndexError(f"t must be in [0, {len(snapshots) - 1}]")
    _validate_structure_order(order)
    if not isinstance(cmax, int):
        raise TypeError("cmax must be an integer")
    if cmax < 0:
        raise ValueError("cmax must be non-negative")

    snapshot = snapshots[t]
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"snapshot {t} must be a mapping")
    core_dict = snapshot.get("core_dict")
    edge_list = snapshot.get("edge_list")
    if not isinstance(core_dict, Mapping):
        raise ValueError(f"snapshot {t} must contain a core_dict mapping")
    if not isinstance(edge_list, Sequence):
        raise ValueError(f"snapshot {t} must contain an edge_list sequence")

    value_maps = []
    if order > 1:
        h_index_dicts = _cached_h_index_levels(snapshot, order - 1)
        if h_index_dicts is None:
            h_index_dicts = compute_h_index_levels(edge_list, core_dict, max_order=order - 1)
        value_maps.extend(h_index_dicts[h_order] for h_order in range(1, order))
    value_maps.append(core_dict)

    closed_neighborhood = {u}
    if adjacency is not None:
        if not isinstance(adjacency, Mapping):
            raise TypeError("adjacency must be a mapping")
        closed_neighborhood.update(adjacency.get(u, ()))
    else:
        for edge in edge_list:
            if len(edge) < 2:
                raise ValueError("each edge must contain at least two endpoints")
            left, right = edge[0], edge[1]
            if left == u:
                closed_neighborhood.add(right)
            elif right == u:
                closed_neighborhood.add(left)

    blocks = []
    for values in value_maps:
        block = np.zeros(cmax + 1, dtype=np.float32)
        for node in closed_neighborhood:
            value = int(values.get(node, 0))
            if value < 0:
                raise ValueError("structural feature values must be non-negative")
            block[min(value, cmax)] += 1.0
        block /= len(closed_neighborhood)
        blocks.append(block)

    return np.concatenate(blocks)
