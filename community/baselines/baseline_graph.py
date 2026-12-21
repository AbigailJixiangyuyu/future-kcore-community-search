"""Historical candidates and predicted k-core community recovery."""

from collections import deque
from dataclasses import dataclass
from itertools import islice

import networkit as nk
import numpy as np
from scipy import sparse


# Networkit 11.0.1 still looks up this NumPy alias when bulk-loading COO edges.
if "ulong" not in np.__dict__:
    np.ulong = np.uint64


class SnapshotEdgeScores:
    """Lazy scores shared by queries against one predictor at one snapshot."""

    def __init__(self, scorer, batch_size):
        self.scorer = scorer
        self.batch_size = batch_size
        self.t = None
        self.scores = {}

    def advance(self, t):
        if self.t != t:
            self.scores.clear()
            self.t = t

    def select(self, pairs, threshold):
        """Filter a stream of unique historical pairs (u < v) in candidate order."""
        accepted = []
        # Gather misses across GPU batches; DyG can still bucket by sequence length.
        chunk_size = max(16384, self.batch_size)
        pairs = iter(pairs)
        while chunk := list(islice(pairs, chunk_size)):
            missing = [pair for pair in chunk if pair not in self.scores]
            if missing:
                values = self.scorer.score_edges(
                    np.asarray(missing, dtype=np.int64), target_t=self.t + 1,
                    batch_size=self.batch_size,
                )
                self.scores.update(zip(missing, values.tolist()))
            accepted.extend(pair for pair in chunk if self.scores[pair] >= threshold)
        return accepted


def component_after_peeling(nodes, edges, q, k):
    """Return q's connected component of the induced k-core graph."""
    adjacency = {node: set() for node in nodes}
    for u, v in edges:
        if u != v and u in adjacency and v in adjacency:
            adjacency[u].add(v)
            adjacency[v].add(u)
    return component_from_adjacency(adjacency, q, k)


def component_from_adjacency(adjacency, q, k):
    """Peel an undirected adjacency mapping and return q's k-core component."""
    if q not in adjacency:
        return frozenset()
    degree = {node: len(neighbors) for node, neighbors in adjacency.items()}
    removed = set()
    queue = deque(node for node, count in degree.items() if count < k)
    while queue:
        node = queue.popleft()
        if node in removed:
            continue
        removed.add(node)
        for neighbor in adjacency[node] - removed:
            degree[neighbor] -= 1
            if degree[neighbor] < k:
                queue.append(neighbor)
    if q in removed:
        return frozenset()
    visited = {q}
    queue = deque([q])
    while queue:
        for neighbor in adjacency[queue.popleft()] - removed - visited:
            visited.add(neighbor)
            queue.append(neighbor)
    return frozenset(visited)


@dataclass
class PredictedGraph:
    nodes: np.ndarray
    adjacency: sparse.csr_matrix

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=np.int64)
        if self.adjacency.shape != (len(self.nodes), len(self.nodes)):
            raise ValueError("predicted adjacency shape does not match nodes")
        self.node_positions = {
            int(node): position for position, node in enumerate(self.nodes)
        }
        self._community_cache = {}

    @property
    def edge_count(self):
        return int(self.adjacency.nnz // 2)

    def iter_edges(self):
        pointers, indices = self.adjacency.indptr, self.adjacency.indices
        for i, u in enumerate(self.nodes):
            for j in indices[pointers[i]:pointers[i + 1]]:
                v = self.nodes[j]
                if u < v:
                    yield int(u), int(v)

    def induced_edges(self, community):
        """Materialize only predicted edges inside the returned community."""
        nodes = np.asarray(sorted(community), dtype=np.int64)
        positions = [self.node_positions[int(node)] for node in nodes]
        edges = sparse.triu(
            self.adjacency[positions][:, positions], k=1, format="coo"
        )
        return frozenset(
            (int(nodes[u]), int(nodes[v])) for u, v in zip(edges.row, edges.col)
        )

    def community(self, candidate_nodes, q, k):
        """Return q's connected component in the induced predicted k-core."""
        candidate_nodes = sorted(set(candidate_nodes))
        if q not in candidate_nodes or k <= 0:
            return frozenset()
        cache_key = (tuple(candidate_nodes), k)
        cached = self._community_cache.get(cache_key)
        if cached is not None:
            return cached.get(q, frozenset())
        try:
            positions = np.fromiter(
                (self.node_positions[node] for node in candidate_nodes),
                dtype=np.int64,
                count=len(candidate_nodes),
            )
        except KeyError as error:
            raise ValueError(
                "candidate node is absent from the predicted graph"
            ) from error

        induced = sparse.triu(
            self.adjacency[positions][:, positions], k=1, format="coo"
        )
        graph = nk.GraphFromCoo(
            (
                induced.row.astype(np.int64, copy=False),
                induced.col.astype(np.int64, copy=False),
            ),
            n=len(candidate_nodes),
        )
        core_scores = nk.centrality.CoreDecomposition(graph).run().scores()

        communities = {}
        unseen = {
            position for position, score in enumerate(core_scores) if score >= k
        }
        while unseen:
            start = next(iter(unseen))
            visited = {start}
            unseen.remove(start)
            queue = deque([start])
            while queue:
                node = queue.popleft()
                for neighbor in graph.iterNeighbors(node):
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        visited.add(neighbor)
                        queue.append(neighbor)
            component = frozenset(
                candidate_nodes[position] for position in visited
            )
            for node in component:
                communities[node] = component
        self._community_cache[cache_key] = communities
        return communities.get(q, frozenset())
