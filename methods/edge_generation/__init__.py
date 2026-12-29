"""Query-local edge generation from BFS candidates, coreness and T-PPR rows."""

from numbers import Integral

from . import legacy, paper
from .result import PredictedEdgeResult

DEFAULT_EDGE_STRATEGY = "legacy"
EDGE_STRATEGIES = {"legacy": legacy, "paper": paper}


def generate_edges(nodes, predicted_coreness, k, *, scores_for_node, q=None,
                   strategy=DEFAULT_EDGE_STRATEGY, influences_for_node=None,
                   query_time=None, historical_scores=None) -> PredictedEdgeResult:
    """Use current, unnormalized T-PPR scores summed by endpoint.

    Both strategies work on private copies. Paper requires the query vertex q.
    Legacy also needs the raw time-stamped records and historical score lookup.
    """
    if strategy not in EDGE_STRATEGIES:
        raise ValueError(f"unknown edge strategy: {strategy}")
    if not isinstance(k, Integral) or k < 1:
        raise ValueError("k must be a positive integer")

    nodes = set(nodes)
    effective, direct = {}, {}
    for node in sorted(nodes):
        value = predicted_coreness[node]
        if not isinstance(value, Integral) or value < 0:
            raise ValueError("predicted coreness must be a nonnegative integer")
        effective[node] = int(value)
        direct[node] = {
            candidate: score for candidate, score in scores_for_node(node).items()
            if candidate in nodes and candidate != node
        }
    return EDGE_STRATEGIES[strategy].generate(
        effective, direct, k, q=q, influences_for_node=influences_for_node,
        query_time=query_time, historical_scores=historical_scores,
    )
