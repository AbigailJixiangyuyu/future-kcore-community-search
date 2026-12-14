"""Predict next-snapshot communities from checkpoint-backed TFWaveFormer links."""

from collections import defaultdict

import numpy as np

from community.baselines.baseline_graph import component_after_peeling
from community.result import CommunityResult


KS = (3, 4, 5, 6, 7)


class TFWaveFormerCommunityPredictor:
    """Incrementally index history; never inspect target snapshot during query."""

    def __init__(self, snapshots, link_predictor, *, threshold=0.5, batch_size=128):
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be finite and in [0, 1]")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.snapshots = snapshots
        self.link_predictor = link_predictor
        self.threshold = float(threshold)
        self.batch_size = batch_size
        self.prepared_t = -1
        self.communities = []
        self.adjacency = defaultdict(set)

    def prepare_time(self, t):
        self._prepare_time(t, initializing=False)

    def initialize_time(self, t):
        self._prepare_time(t, initializing=True)

    def _prepare_time(self, t, *, initializing):
        if not isinstance(t, int) or not 0 <= t < len(self.snapshots) - 1:
            raise IndexError("prediction requires t and a next-snapshot slot")
        if t < self.prepared_t:
            raise ValueError("cannot move history backwards")
        # Verify fitted history before exposing newly indexed candidates.
        if initializing:
            self.link_predictor.initialize_time(t)
        else:
            self.link_predictor.prepare_time(t)
        for step in range(self.prepared_t + 1, t + 1):
            snapshot = self.snapshots[step]
            self.communities.append(snapshot["k_core_comps"])
            for u, v, *_ in snapshot["edge_list"]:
                u, v = int(u), int(v)
                if u != v:
                    self.adjacency[u].add(v)
                    self.adjacency[v].add(u)
        self.prepared_t = t

    def candidate(self, q, k):
        nodes = set()
        for by_k in self.communities:
            info = by_k.get(k)
            if info is not None and q in info["node_set"]:
                for component in info["components"]:
                    if q in component:
                        nodes.update(component)
                        break
        return frozenset(nodes)

    def predict_candidate_edges(self, q, k, t):
        if self.prepared_t != t:
            self.prepare_time(t)
        if k not in KS:
            raise ValueError("k must be in 3..7")
        if t < self.link_predictor.fit_end_t:
            raise ValueError("query time precedes fit_end_t")
        candidate = self.candidate(q, k)
        accepted = []
        batch = []

        def score_batch():
            if batch:
                scores = self.link_predictor.score_edges(
                    np.asarray(batch, dtype=np.int64), target_t=t + 1,
                    batch_size=self.batch_size,
                )
                accepted.extend(pair for pair, score in zip(batch, scores)
                                if score >= self.threshold)

        for u in sorted(candidate):
            for v in sorted(self.adjacency[u] & candidate):
                if u < v:
                    batch.append((u, v))
                    if len(batch) == self.batch_size:
                        score_batch()
                        batch = []
        score_batch()
        return candidate, accepted

    def query_community(self, q, k, t):
        nodes, edges = self.predict_candidate_edges(q, k, t)
        return CommunityResult.from_edges(component_after_peeling(nodes, edges, q, k), edges)
