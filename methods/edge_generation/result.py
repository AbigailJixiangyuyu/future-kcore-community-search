"""Materialized community and query-local diagnostics for either edge strategy."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PredictedEdgeResult:
    """Final nodes and edges, plus diagnostics from the full BFS candidate set."""

    nodes: tuple
    edges: tuple
    h_max: dict
    effective_coreness: dict
    node_update_count: int
    reprocessed_node_count: int
    core_updates: tuple
    edge_cases: dict
    candidate_count: Optional[int] = None

    def __post_init__(self):
        # Older callers constructed results for a fixed BFS vertex set.
        if self.candidate_count is None:
            self.candidate_count = len(self.nodes)

    @property
    def edge_case_counts(self):
        """Only the single-query CLI requests attribution statistics."""
        counts = [0, 0, 0]
        for case in self.edge_cases.values():
            counts[case - 1] += 1
        return tuple(counts)

    @property
    def edge_case_ratios(self):
        return tuple(count / len(self.edges) if self.edges else None
                     for count in self.edge_case_counts)

    def edge_metrics(self):
        """JSON-ready final-edge counts and fractions (undefined for no edges)."""
        return {
            **{f"edge_case{i}_count": count
               for i, count in enumerate(self.edge_case_counts, 1)},
            **{f"edge_case{i}_ratio": ratio
               for i, ratio in enumerate(self.edge_case_ratios, 1)},
        }

    def core_reduction_metrics(self):
        """Case-3 unique lowered nodes divided by all selected BFS nodes."""
        count = len({node for node, _, _ in self.core_updates})
        return {
            "case3_lowered_node_count": count,
            "case3_lowered_node_ratio": count / self.candidate_count if self.candidate_count else None,
        }
