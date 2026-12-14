"""Recover a k-core community from a single temporal link predictor."""

from collections import defaultdict
from itertools import islice

from community.baselines.baseline_graph import component_after_peeling
from community.result import CommunityResult


class TemporalCommunity:
    def __init__(self, link, threshold, batch_size):
        if not 0 <= threshold <= 1 or batch_size < 1:
            raise ValueError("invalid link threshold or batch size")
        self.link = link
        self.snapshots = link.snapshots
        self.threshold = threshold
        self.batch_size = batch_size
        self.components = []
        self.adjacency = defaultdict(set)

    def _index(self, t):
        for i in range(len(self.components), t + 1):
            snapshot = self.snapshots[i]
            self.components.append(snapshot["k_core_comps"])
            for u, v, *_ in snapshot["edge_list"]:
                if u != v:
                    self.adjacency[int(min(u, v))].add(int(max(u, v)))

    def initialize_time(self, t):
        self.link.initialize_time(t)
        self._index(t)

    def prepare_time(self, t):
        self.link.prepare_time(t)
        self._index(t)

    def predict_candidate_edges(self, q, k, t):
        self.prepare_time(t)
        nodes = set()
        for by_k in self.components:
            for component in by_k.get(k, {}).get("components", ()):
                if q in component:
                    nodes.update(component)
                    break
        pairs = ((u, v) for u in sorted(nodes) for v in sorted(self.adjacency[u] & nodes))
        accepted = []
        while True:
            # Allow the pair encoder to bucket by sequence length before applying
            # the GPU batch limit. No predictions are cached between queries.
            chunk = max(self.batch_size, 16384) if self.link.method == "dygformer" else self.batch_size
            batch = list(islice(pairs, chunk))
            if not batch:
                return nodes, accepted
            scores = self.link.score_edges(batch, target_t=t + 1, batch_size=self.batch_size)
            accepted.extend(pair for pair, p in zip(batch, scores) if p >= self.threshold)

    def query_community(self, q, k, t):
        nodes, edges = self.predict_candidate_edges(q, k, t)
        return CommunityResult.from_edges(component_after_peeling(nodes, edges, q, k), edges)
