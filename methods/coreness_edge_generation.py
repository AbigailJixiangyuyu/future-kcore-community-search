"""Backward-compatible entry point for the original edge generator."""

from .edge_generation import PredictedEdgeResult, generate_edges

__all__ = ["PredictedEdgeResult", "generate_predicted_edges"]


def generate_predicted_edges(nodes, predicted_coreness, influences_for_node, k,
                             *, scores_for_node, query_time, historical_scores):
    return generate_edges(
        nodes, predicted_coreness, k, strategy="legacy", scores_for_node=scores_for_node,
        influences_for_node=influences_for_node, query_time=query_time,
        historical_scores=historical_scores,
    )
