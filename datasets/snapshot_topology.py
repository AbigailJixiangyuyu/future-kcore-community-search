"""Shared sparse topology and exact per-snapshot k-core preparation."""

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def snapshot_csr(edge_list, nodes):
    """Pack unique undirected neighbors, keeping declared nodes first."""
    adjacency = {node: set() for node in nodes}
    for edge in edge_list:
        if len(edge) < 2:
            raise ValueError("each edge must contain at least two endpoints")
        u, v = edge[0], edge[1]
        adjacency.setdefault(u, set())
        adjacency.setdefault(v, set())
        if u != v:
            adjacency[u].add(v)
            adjacency[v].add(u)
    node_ids = list(adjacency)
    rows = {node: row for row, node in enumerate(node_ids)}
    offsets = np.empty(len(node_ids) + 1, dtype=np.int64)
    offsets[0] = 0
    degrees = np.fromiter(map(len, adjacency.values()), dtype=np.int64, count=len(node_ids))
    np.cumsum(degrees, out=offsets[1:])
    neighbors = np.fromiter(
        (rows[neighbor] for adjacent in adjacency.values() for neighbor in adjacent),
        dtype=np.int64, count=int(offsets[-1]),
    )
    return node_ids, offsets, neighbors


@njit(cache=True, nogil=True)
def core_numbers(offsets, neighbors):
    """Degree-bin core decomposition (Batagelj-Zaversnik) on a simple graph."""
    cores = offsets[1:] - offsets[:-1]
    size = len(cores)
    if not size:
        return cores
    bins = np.zeros(cores.max() + 1, dtype=np.int64)
    for degree in cores:
        bins[degree] += 1
    next_position = 0
    for degree in range(len(bins)):
        count = bins[degree]
        bins[degree] = next_position
        next_position += count

    positions = np.empty(size, dtype=np.int64)
    vertices = np.empty(size, dtype=np.int64)
    next_free = bins.copy()
    for vertex in range(size):
        degree = cores[vertex]
        position = next_free[degree]
        positions[vertex] = position
        vertices[position] = vertex
        next_free[degree] += 1

    for position in range(size):
        vertex = vertices[position]
        for edge_index in range(offsets[vertex], offsets[vertex + 1]):
            other = neighbors[edge_index]
            degree = cores[other]
            if degree > cores[vertex]:
                # Move the neighbor to the head of its bin before reducing its degree.
                previous = positions[other]
                head = bins[degree]
                first = vertices[head]
                vertices[previous], vertices[head] = first, other
                positions[first], positions[other] = previous, head
                bins[degree] += 1
                cores[other] -= 1
    return cores


def k_core_components(node_ids, offsets, neighbors, cores, ks):
    """Get components by filtering the shared CSR with the already computed cores."""
    if not ks or not len(cores) or cores.max() < min(ks):
        return {}
    graph = csr_matrix((np.ones(len(neighbors), dtype=np.bool_), neighbors, offsets),
                       shape=(len(node_ids), len(node_ids)))
    result = {}
    for k in ks:
        rows = np.flatnonzero(cores >= k)
        if not len(rows):
            continue
        count, labels = connected_components(graph[rows][:, rows], directed=False)
        components = [set() for _ in range(count)]
        nodes = [node_ids[row] for row in rows]
        for node, label in zip(nodes, labels):
            components[label].add(node)
        result[k] = {"node_set": set(nodes), "components": [frozenset(c) for c in components]}
    return result
