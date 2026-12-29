"""SIGMOD Stage 2. Deficit-driven x-operator on the current T-PPR rows."""

import heapq

from .result import PredictedEdgeResult

RETAIN_HISTORY = False
DETAILS = {
    "deficit_policy": "remaining_support_with_cascading_removal_below_k",
    "second_order_scoring": "current_tppr_vertex_product_sum",
    "node_processing_order": "target_core_desc_id_asc",
    "postprocessing": "query_connected_component",
}


def _h_index(values):
    h = 0
    for value in sorted(values, reverse=True):
        if value <= h:
            break
        h += 1
    return h


class _Construction:
    def __init__(self, effective, direct, k):
        self.k = k
        self.direct = direct
        self.core = {v: c for v, c in effective.items() if c >= k}
        self.adj = {v: set() for v in self.core}
        # support[v] counts only neighbors whose current target is at least c_v.
        self.support = dict.fromkeys(self.core, 0)
        self.cases = {}
        self.updates = []
        self.h_max = {}
        self.pending = [(-c, v) for v, c in self.core.items()]
        heapq.heapify(self.pending)
        self.queued = set(self.core)

    def _schedule(self, v):
        if v not in self.queued and self.support[v] < self.core[v]:
            heapq.heappush(self.pending, (-self.core[v], v))
            self.queued.add(v)

    def _eligible(self, v, u):
        if u == v or u not in self.core or u in self.adj[v]:
            return False
        return self.core[u] > self.core[v] or (
            self.core[u] == self.core[v] and self.support[u] < self.core[u]
        )

    def _connect(self, v, u, case):
        self.adj[v].add(u)
        self.adj[u].add(v)
        self.support[v] += 1
        if self.core[v] == self.core[u]:
            self.support[u] += 1
        self.cases[min(v, u), max(v, u)] = case

    def _expand(self, v):
        # Middle vertices need only be in V_c, even if saturated or already
        # linked to v. Both legs use the vertex-aggregated row at time t.
        scores = {}
        for u, first in self.direct[v].items():
            if u not in self.core:
                continue
            for w, second in self.direct[u].items():
                if self._eligible(v, w):
                    scores[w] = scores.get(w, 0.0) + first * second
        remaining = self.core[v] - self.support[v]
        for w in heapq.nsmallest(remaining, scores, key=lambda w: (-scores[w], w)):
            self._connect(v, w, 3)

    def _lower(self, v):
        old = self.core[v]
        self.updates.append((v, old, old - 1))
        # A one-level decrease removes exactly one support from each neighbor
        # at the old level. No other neighbor crosses its support threshold.
        for u in self.adj[v]:
            if self.core[u] == old:
                self.support[u] -= 1
                self._schedule(u)
        if old == self.k:
            del self.core[v], self.support[v]
            for u in self.adj.pop(v):
                self.adj[u].remove(v)
                del self.cases[min(v, u), max(v, u)]
            return
        self.core[v] = old - 1
        self.support[v] = sum(self.core[u] >= old - 1 for u in self.adj[v])
        self._schedule(v)

    def _process(self, v):
        deficit = self.core[v] - self.support[v]
        if deficit <= 0:
            return
        row = self.direct[v]
        candidates = [u for u in row if self._eligible(v, u)]
        h = self.h_max[v] = _h_index(self.core[u] for u in candidates)
        if h == deficit:
            # A stable neighborhood may contain more than 'deficit' vertices.
            for u in candidates:
                self._connect(v, u, 1)
        elif h > deficit:
            for u in heapq.nsmallest(deficit, candidates, key=lambda u: (-row[u], u)):
                self._connect(v, u, 2)
        else:
            for u in candidates:
                self._connect(v, u, 3)
            self._expand(v)
            if self.support[v] < self.core[v]:
                self._lower(v)

    def run(self, q):
        count = 0
        initial = len(self.pending)
        # Only the popped vertex can change its own priority. Every requeue
        # follows a strict decrease, so the cascade terminates.
        while self.pending:
            _, v = heapq.heappop(self.pending)
            self.queued.remove(v)
            self._process(v)
            count += 1

        # The historical BFS may have crossed edges that were never generated.
        component = {q} if q in self.core else set()
        stack = list(component)
        while stack:
            unseen = self.adj[stack.pop()] - component
            component.update(unseen)
            stack.extend(unseen)
        nodes = tuple(sorted(component))
        cases = {edge: case for edge, case in self.cases.items() if edge[0] in component}
        return PredictedEdgeResult(
            nodes=nodes, edges=tuple(sorted(cases)), edge_cases=cases,
            candidate_count=len(self.direct),
            effective_coreness={v: self.core[v] for v in nodes},
            h_max={v: self.h_max.get(v, 0) for v in nodes},
            node_update_count=count, reprocessed_node_count=count - initial,
            core_updates=tuple(self.updates),
        )


def generate(effective, direct, k, *, q, **_):
    if q is None:
        raise ValueError("paper edge generation requires q")
    return _Construction(effective, direct, k).run(q)
