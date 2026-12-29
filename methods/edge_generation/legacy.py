"""Original fixed-BFS-set generation with temporal two-hop propagation."""

import heapq

from .result import PredictedEdgeResult

RETAIN_HISTORY = True
DETAILS = {
    "deficit_policy": "immediate_effective_core_two_hop_product_sum_to_k",
    "second_order_scoring": "recordwise_tppr_through_min_arrival_plus_one_and_t",
    "node_processing_order": "affected_visited_first_then_effective_core_desc_id_asc",
    "postprocessing": "none",
}


class _TemporalSecondScores:
    """Pair each raw first-leg record with a historical Top-L row."""

    def __init__(self, direct, influences_for_node, historical_scores, query_time):
        self.direct = direct
        self.influences_for_node = influences_for_node
        self.historical_scores = historical_scores
        self.query_time = query_time
        self.parts = {}
        self.rows = {}

    def first_legs(self, source):
        if source not in self.parts:
            candidates = self.direct[source]
            records = self.influences_for_node(source) if candidates else ()
            self.parts[source] = tuple(
                ((record.node, min(record.time + 1, self.query_time)), record.score)
                for record in records
                if record.node in candidates
            )
        return self.parts[source]

    def second_leg(self, key):
        if key not in self.rows:
            middle, time = key
            self.rows[key] = {
                endpoint: score
                for endpoint, score in self.historical_scores(middle, time).items()
                if endpoint in self.direct and endpoint != middle
            }
        return self.rows[key]

    def __getitem__(self, source):
        scores = {}
        for key, first_score in self.first_legs(source):
            for endpoint, second_score in self.second_leg(key).items():
                if endpoint != source:
                    contribution = first_score * second_score
                    scores[endpoint] = scores.get(endpoint, 0.0) + contribution
        return scores


class _TemporalCandidateDependencies:
    """Find visited sources using a lowered endpoint in either candidate list."""

    def __init__(self, direct, second):
        self.reverse_direct = {node: set() for node in direct}
        for source, candidates in direct.items():
            for candidate in candidates:
                self.reverse_direct[candidate].add(source)
        self.second = second
        self.pending_sources = []
        self.sources_by_row = {}
        self.rows_by_endpoint = {}

    def visit(self, source):
        self.pending_sources.append(source)

    def __getitem__(self, node):
        # Index visited sources on the first lowering that needs them. Several
        # sources can use the same archived row; index its endpoints just once.
        for source in self.pending_sources:
            for key, _ in self.second.first_legs(source):
                if key not in self.sources_by_row:
                    self.sources_by_row[key] = set()
                    for endpoint in self.second.second_leg(key):
                        self.rows_by_endpoint.setdefault(endpoint, set()).add(key)
                self.sources_by_row[key].add(source)
        self.pending_sources.clear()
        affected = set(self.reverse_direct[node])
        for key in self.rows_by_endpoint.get(node, ()):
            affected.update(self.sources_by_row[key])
        affected.discard(node)
        return affected


def generate(effective, direct, k, *, influences_for_node, query_time, historical_scores, **_):
    if influences_for_node is None or historical_scores is None or query_time is None:
        raise ValueError("legacy edge generation requires temporal T-PPR inputs")
    second = _TemporalSecondScores(
        direct, influences_for_node, historical_scores, query_time,
    )
    return _ImmediateEdgePropagation(effective, direct, second, k).run()


class _ImmediateEdgePropagation:
    """Priority worklist with directed selection ownership for an undirected graph.

    Effective cores only decrease. With cores fixed, normal-branch selections
    are fixed and deficient branches retain valid selections and only add edges.
    This avoids mutual withdrawal/readdition of valid edges and terminates.
    """

    def __init__(self, effective, direct, second, k):
        self.effective = dict(effective)
        self.direct = direct
        self.second = second
        self.k = k
        self.selected = {v: set() for v in effective}
        self.owners = {v: set() for v in effective}
        self.adjacency = {v: set() for v in effective}
        self.edge_cases = {}
        self.dependents = _TemporalCandidateDependencies(direct, second)
        self.rankings = {}
        for source in effective:
            self.rankings[source] = (
                sorted(direct[source], key=lambda v: (-direct[source][v], v)),
                None,
            )
        self.capacities = {}
        self.update_count = 0
        self.core_updates = []
        self.heap = []
        self.queued = {}
        self.sequence = 0
        for node in sorted(effective):
            self._enqueue(node, urgent=False)

    def _second_ranking(self, node):
        """Sort only when case 3 reaches two-hop candidates; reuse on revisits."""
        direct, second = self.rankings[node]
        if second is None:
            scores = self.second[node]
            second = sorted(scores, key=lambda v: (-scores[v], v))
            self.rankings[node] = (direct, second)
        return second

    def _enqueue(self, node, urgent):
        priority = 0 if urgent else 1
        key = (priority, -self.effective[node], node)
        previous = self.queued.get(node)
        if previous is not None and previous[:3] == key:
            return
        if previous is not None and previous[0] < priority:
            return
        self.sequence += 1
        entry = key + (self.sequence,)
        self.queued[node] = entry
        heapq.heappush(self.heap, entry)

    def _revalidate(self, nodes):
        for node in sorted(self.capacities.keys() & nodes):
            self._enqueue(node, urgent=True)

    def _add_selection(self, source, target, case):
        if target not in self.adjacency[source]:
            self.edge_cases[tuple(sorted((source, target)))] = case
        self.selected[source].add(target)
        self.owners[target].add(source)
        self.adjacency[source].add(target)
        self.adjacency[target].add(source)

    def _remove_selection(self, source, target):
        self.selected[source].remove(target)
        self.owners[target].remove(source)
        # Keep the undirected edge if the opposite endpoint still selected it.
        if source not in self.selected[target]:
            self.adjacency[source].remove(target)
            self.adjacency[target].remove(source)
            del self.edge_cases[tuple(sorted((source, target)))]
            self._revalidate((source, target))

    def _capacity(self, node):
        capacity = 0
        for rank, value in enumerate(sorted(
            (self.effective[v] for v in self.direct[node]), reverse=True
        ), 1):
            if value < rank:
                break
            capacity = rank
        return capacity

    def _support_count(self, node):
        target = self.effective[node]
        return sum(self.effective[v] >= target for v in self.adjacency[node])

    def _lower(self, node):
        previous = self.effective[node]
        self.effective[node] = previous - 1  # Visible immediately, not at round end.
        self.core_updates.append((node, previous, previous - 1))
        affected = self.dependents[node] | self.adjacency[node] | {node}
        # Withdraw obsolete selections before any other vertex is processed.
        for owner in sorted(self.owners[node]):
            if self.effective[owner] > self.effective[node]:
                self._remove_selection(owner, node)
        self._revalidate(affected)

    def _process_node(self, node):
        if node not in self.capacities:
            self.dependents.visit(node)
        self.update_count += 1
        # Decreasing a candidate's core requeues its visited dependents, so
        # the last capacity computed for each node is also its final value.
        capacity = self.capacities[node] = self._capacity(node)
        core = self.effective[node]
        if core == 0:
            return
        if capacity >= core:
            eligible = [v for v in self.rankings[node][0]
                        if self.effective[v] >= core]
            desired = set(eligible[:core] if capacity > core else eligible)
            for target in sorted(self.selected[node] - desired):
                self._remove_selection(node, target)
            for target in sorted(desired - self.selected[node]):
                self._add_selection(node, target, 2 if capacity > core else 1)
            return

        # Case 3: preserve valid existing choices; do not withdraw merely because
        # another endpoint now provides sufficient support.
        # No other node is processed during this call. Each added edge below is
        # new and eligible, so its contribution is exactly one until we yield.
        support = self._support_count(node)
        for order in range(2):
            if support >= core:
                return
            ranked = (self.rankings[node][0] if order == 0
                      else self._second_ranking(node))
            for candidate in ranked:
                if support >= core:
                    return
                if (candidate not in self.adjacency[node]
                        and self.effective[candidate] >= core):
                    self._add_selection(node, candidate, 3)
                    support += 1
        if support < core and core > self.k:
            # Yield after each decrease so previously processed affected nodes
            # can react before unrelated, never-visited nodes are processed.
            self._lower(node)

    def run(self):
        while self.heap:
            entry = heapq.heappop(self.heap)
            node = entry[2]
            if self.queued.get(node) != entry:
                continue
            del self.queued[node]
            self._process_node(node)
        return PredictedEdgeResult(
            nodes=tuple(sorted(self.effective)),
            candidate_count=len(self.effective),
            edges=tuple(sorted(self.edge_cases)),
            h_max=self.capacities,
            effective_coreness=self.effective,
            node_update_count=self.update_count,
            reprocessed_node_count=self.update_count - len(self.capacities),
            core_updates=tuple(self.core_updates),
            edge_cases=self.edge_cases,
        )
