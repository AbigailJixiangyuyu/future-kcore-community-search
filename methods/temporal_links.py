"""Causal snapshot data and read-only scoring for independent author models."""

from bisect import bisect_left
from collections import defaultdict
import hashlib

import numpy as np
import torch

from datasets.baseline_split import CURRENT_SPLIT, training_boundaries


def canonical_edges(snapshot):
    return sorted({(min(int(u), int(v)), max(int(u), int(v)))
                   for u, v, *_ in snapshot["edge_list"] if u != v})


class History:
    def __init__(self):
        self.ids = {}
        self.rows = defaultdict(list)
        self.digest = hashlib.sha256()
        self.t = -1

    def append(self, edges):
        self.t += 1
        timestamp = self.t + 1  # zero is reserved for padding
        self.digest.update(np.asarray([timestamp, len(edges)], dtype="<i8").tobytes())
        self.digest.update(np.asarray(edges, dtype="<i8").tobytes())
        indexed = []
        for a, b in edges:
            u = self.ids.setdefault(a, len(self.ids) + 1)
            v = self.ids.setdefault(b, len(self.ids) + 1)
            indexed.append((u, v))
            self.rows[u].append((timestamp, v))
            self.rows[v].append((timestamp, u))
        return indexed

    def get_temporal_neighbor(self, nodes, times, *, num_neighbors=None, n_neighbors=None):
        # The two upstream APIs spell the fanout argument differently.
        count = num_neighbors if num_neighbors is not None else n_neighbors
        neighbors = np.zeros((len(nodes), count), dtype=np.int64)
        stamps = np.zeros_like(neighbors, dtype=np.float32)
        for i, (node, cutoff) in enumerate(zip(nodes, times)):
            row = self.rows.get(node, ())
            end = bisect_left(row, (int(cutoff),))
            if end:
                recent = row[max(0, end - count):end]
                stamps[i, -len(recent):], neighbors[i, -len(recent):] = zip(*recent)
        # A single zero-valued feature row represents all un-attributed edges.
        return neighbors, np.zeros_like(neighbors), stamps


class SnapshotLinks:
    def __init__(self, method, snapshots, device, *, dataset=None, train_nodes=None):
        options = {}
        if method == "tgat":
            from methods.tgat import TGAT as Adapter
        elif method == "tgn":
            from methods.tgn import TGNLinks as Adapter
        elif method == "graphmixer":
            from methods.graphmixer import GraphMixer as Adapter
            options.update(dataset=dataset, train_nodes=train_nodes)
        elif method == "dygformer":
            from methods.dygformer import DyGFormerLinks as Adapter
            options.update(dataset=dataset)
        else:
            raise ValueError("unknown author model: " + method)
        self.method = method
        self.snapshots = snapshots
        self.history = History()
        self.adapter = Adapter(self.history, device, **options)
        self.model = self.adapter.model
        self.fit_end_t = None

    def reset(self):
        self.history = History()
        self.adapter.reset(self.history)

    def observe(self, edges):
        indexed = self.history.append(edges)
        self.adapter.observe(indexed, self.history.t + 1, len(self.history.ids) + 1)

    def indexed_pairs(self, pairs):
        return np.fromiter((self.history.ids.get(int(n), 0) for n in pairs.flat),
                           dtype=np.int64).reshape(-1, 2)

    def ordered_batches(self, pairs):
        if self.method == "dygformer":
            return np.concatenate(list(self.adapter.groups(self.indexed_pairs(pairs))))
        return np.arange(len(pairs))

    def logits(self, pairs):
        if hasattr(self.adapter, "pair_logits"):
            return self.adapter.pair_logits(self.indexed_pairs(pairs))
        nodes, inverse = np.unique(pairs, return_inverse=True)
        # Full-graph evaluation can include isolates without any observed edges.
        ids = np.asarray([self.history.ids.get(int(node), 0) for node in nodes], dtype=np.int64)
        times = np.full(len(ids), self.history.t + 2, dtype=np.float32)
        embeddings = self.adapter.embeddings(ids, times)
        left, right = inverse.reshape(-1, 2).T
        u, v = embeddings[left], embeddings[right]
        decoder = self.model.affinity_score
        return ((decoder(u, v) + decoder(v, u)) * .5).reshape(-1)

    def parameters(self):
        return {k: p for k, p in self.model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def initialize_time(self, t):
        if not self.history.t <= t < len(self.snapshots) - 1:
            raise ValueError("invalid or backwards query time")
        while self.history.t < t:
            self.observe(canonical_edges(self.snapshots[self.history.t + 1]))
            if self.history.t == self.fit_end_t and self.history.digest.hexdigest() != self.digest:
                self.reset()
                raise ValueError("checkpoint fitted on a different snapshot history")

    def prepare_time(self, t):
        if t < self.fit_end_t:
            raise ValueError("query precedes fit_end_t")
        self.initialize_time(t)

    @torch.no_grad()
    def score_edges(self, pairs, *, target_t, batch_size):
        if self.history.t < self.fit_end_t or target_t != self.history.t + 1:
            raise ValueError("prepare the exact history through target_t - 1 first")
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if batch_size < 1 or np.any(pairs[:, 0] == pairs[:, 1]):
            raise ValueError("expected positive batch size and non-self pairs")
        return self._predict(pairs, batch_size)

    @torch.no_grad()
    def _predict(self, pairs, batch_size):
        scores = np.empty(len(pairs), dtype=np.float32)
        if not len(pairs):
            return scores
        order = self.ordered_batches(pairs)
        for start in range(0, len(pairs), batch_size):
            rows = order[start:start + batch_size]
            scores[rows] = self.logits(pairs[rows]).sigmoid().cpu().numpy()
        return scores


def load_predictor(method, snapshots, checkpoint, device, dataset=None):
    state = torch.load(checkpoint, map_location="cpu")
    if state.get("method") != method:
        raise ValueError("checkpoint method mismatch: expected " + method)
    if dataset and state.get("dataset") and dataset != state["dataset"]:
        raise ValueError("checkpoint dataset mismatch")
    config = state.get("config", {})
    link = SnapshotLinks(method, snapshots, device, dataset=state.get("dataset"),
                         train_nodes=config.get("train_nodes"))
    train_end, fit_end = training_boundaries(len(snapshots))
    if (state["split_rule"] != CURRENT_SPLIT or state["train_end_t"] != train_end
            or state["revision"] != link.adapter.revision or state["fit_end_t"] != fit_end
            or state["layers"] != link.adapter.layers or state["neighbors"] != link.adapter.neighbors
            or config != getattr(link.adapter, "config", {})
            or state["snapshot_count"] != len(snapshots)):
        raise ValueError("incompatible source revision or snapshot split")
    params = link.parameters()
    if params.keys() != state["weights"].keys():
        raise ValueError("incompatible model weights")
    with torch.no_grad():
        for key, value in params.items():
            value.copy_(state["weights"][key])
    link.fit_end_t = fit_end
    link.train_end_t = state["train_end_t"]
    link.split_rule = state["split_rule"]
    link.digest = state["history_sha256"]
    link.model.eval()
    return link
