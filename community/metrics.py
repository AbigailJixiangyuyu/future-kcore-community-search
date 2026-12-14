"""Metrics shared by community predictors and evaluators."""

from collections import OrderedDict, defaultdict

from datasets.community_eval_builder import set_metrics


def induced_truth_edges(target_snapshot, true_community):
    community = set(true_community)
    return frozenset(
        (min(u, v), max(u, v))
        for u, v, *_ in target_snapshot["edge_list"]
        if u != v and u in community and v in community
    )


def edge_set_metrics(predicted_edges, truth_edges):
    prediction = {
        (min(u, v), max(u, v))
        for u, v in predicted_edges if u != v
    }
    return {
        f"edge_{name}": value
        for name, value in set_metrics(prediction, truth_edges).items()
    }


def induced_edge_metrics(predicted_edges, target_snapshot, true_community):
    return edge_set_metrics(
        predicted_edges, induced_truth_edges(target_snapshot, true_community),
    )


class CandidateEdgeTruth:
    """Index one target snapshot for repeated induced-edge comparisons."""

    def __init__(self, edges):
        self.neighbors = defaultdict(set)
        for u, v, *_ in edges:
            if u != v:
                self.neighbors[min(u, v)].add(max(u, v))
        self.counts = OrderedDict()

    def f1(self, candidate_nodes, predicted_edges):
        """Score the unique canonical pairs supplied by a baseline adapter."""
        nodes = frozenset(candidate_nodes)
        if nodes not in self.counts:
            self.counts[nodes] = sum(
                len(neighbors & nodes) for u in nodes
                if (neighbors := self.neighbors.get(u))
            )
            if len(self.counts) > 8:
                self.counts.popitem(last=False)
        else:
            self.counts.move_to_end(nodes)
        truth_count = self.counts[nodes]
        if not truth_count:
            return 0.0, True
        predicted_count = overlap = 0
        for u, v in predicted_edges:
            predicted_count += 1
            overlap += v in self.neighbors.get(u, ())
        return 2.0 * overlap / (predicted_count + truth_count), False
