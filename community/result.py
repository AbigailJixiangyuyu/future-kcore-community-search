"""Materialized node and undirected edge sets of a predicted community."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CommunityResult:
    nodes: frozenset
    edges: frozenset

    @classmethod
    def from_edges(cls, nodes, edges):
        nodes = frozenset(int(node) for node in nodes)
        edges = frozenset(
            (min(int(u), int(v)), max(int(u), int(v)))
            for u, v in edges if u != v and u in nodes and v in nodes
        )
        return cls(nodes, edges)
