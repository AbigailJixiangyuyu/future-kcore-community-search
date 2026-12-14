"""EAGLE-Hybrid next-snapshot community queries."""

from collections import defaultdict

import numpy as np
from scipy import sparse

from community.baselines.baseline_graph import PredictedGraph
from community.result import CommunityResult


VALID_KS = (3, 4, 5, 6, 7)


class EagleCommunityPredictor:
    """Index historical communities and edges incrementally."""

    def __init__(self, snapshots, scorer, *, threshold, pair_batch_size=65536):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if pair_batch_size <= 0:
            raise ValueError("pair_batch_size must be positive")
        self.snapshots = snapshots
        self.scorer = scorer
        self.threshold = float(threshold)
        self.pair_batch_size = pair_batch_size
        self.prepared_t = None
        self._communities = {k: defaultdict(set) for k in VALID_KS}
        self._neighbors = defaultdict(set)

    def prepare_time(self, t):
        self._prepare_time(t, initializing=False)

    def initialize_time(self, t):
        self._prepare_time(t, initializing=True)

    def _prepare_time(self, t, *, initializing):
        if not isinstance(t, int) or isinstance(t, bool) or not 0 <= t < len(self.snapshots) - 1:
            raise IndexError("prediction requires t and t+1")
        if self.prepared_t is not None and t < self.prepared_t:
            raise ValueError("history cannot move backwards")
        if initializing:
            self.scorer.initialize_time(t)
        else:
            self.scorer.prepare_time(t)
        start = 0 if self.prepared_t is None else self.prepared_t + 1
        for index in range(start, t + 1):
            snapshot = self.snapshots[index]
            for k in VALID_KS:
                for component in snapshot.get("k_core_comps", {}).get(k, {}).get("components", ()):
                    nodes = frozenset(int(node) for node in component)
                    for node in nodes:
                        self._communities[k][node].update(nodes)
            for u, v, *_ in snapshot["edge_list"]:
                u, v = int(u), int(v)
                if u != v:
                    left, right = min(u, v), max(u, v)
                    self._neighbors[left].add(right)
            self.prepared_t = index

    def candidate(self, q, k, t):
        if k not in VALID_KS:
            raise ValueError("k must be 3..7")
        if t != self.prepared_t:
            raise ValueError("prepare requested time first")
        if t < self.scorer.config.fit_end_t:
            raise ValueError("query time precedes fit_end_t")
        return frozenset(self._communities[k].get(q, ()))

    def predict_candidate_edges(self, q, k, t):
        if self.prepared_t != t:
            self.prepare_time(t)
        candidate = self.candidate(q, k, t)
        nodes = sorted(candidate)
        # Read only edges observed through t; no all-snapshot edge index.
        pairs = [(u, v) for u in nodes for v in sorted(self._neighbors.get(u, ()))
                 if v in candidate]
        selected = []
        for start in range(0, len(pairs), self.pair_batch_size):
            batch = np.asarray(pairs[start:start + self.pair_batch_size], dtype=np.int64)
            scores = self.scorer.score_edges(batch, target_t=t + 1,
                                              batch_size=self.pair_batch_size)
            selected.extend(tuple(edge) for edge in batch[scores >= self.threshold])
        return nodes, selected

    def query_community(self, q, k, t):
        nodes, selected = self.predict_candidate_edges(q, k, t)
        if selected:
            positions = {node: i for i, node in enumerate(nodes)}
            indices = np.asarray([(positions[u], positions[v]) for u, v in selected], dtype=np.int64)
            row = np.concatenate((indices[:, 0], indices[:, 1]))
            col = np.concatenate((indices[:, 1], indices[:, 0]))
            adjacency = sparse.csr_matrix((np.ones(len(row), dtype=np.bool_), (row, col)),
                                          shape=(len(nodes), len(nodes)))
        else:
            adjacency = sparse.csr_matrix((len(nodes), len(nodes)), dtype=np.bool_)
        graph = PredictedGraph(nodes, adjacency)
        community = graph.community(nodes, q, k)
        return CommunityResult.from_edges(community, graph.induced_edges(community))
