"""Pair-conditioned inference using the authors' DyGFormer and MergeLayer."""

from bisect import bisect_left
from collections import defaultdict

import numpy as np
import torch

from third_party.DyGFormer.models.DyGFormer import DyGFormer
from third_party.DyGFormer.models.modules import MergeLayer


def count_appearances(src, dst, device):
    """Vectorized counterpart of the author's per-example dictionary counts."""
    ids = np.concatenate((src, dst), axis=1)
    # Separate ID namespaces per example before counting across the batch.
    keys = ids + np.arange(len(ids))[:, None] * (ids.max() + 1)
    _, indices = np.unique(keys, return_inverse=True)
    indices = indices.reshape(keys.shape)
    width = src.shape[1]
    size = indices.max() + 1
    left = np.bincount(indices[:, :width].ravel(), minlength=size)
    right = np.bincount(indices[:, width:].ravel(), minlength=size)
    counts = np.stack((left, right), axis=1)[indices].astype(np.float32)
    counts[ids == 0] = 0.
    result = torch.from_numpy(counts).to(device)
    return result[:, :width], result[:, width:].flip(-1)


class DyGFormerLinks:
    revision = "3aacc36b94b8d2d8293d70a74fdf6d39089b4163"
    layers = 2

    def __init__(self, history, device, dataset):
        self.history = history
        self.recent = {}
        self.device = device
        length, self.patch = {"mooc": (256, 8), "reddit": (64, 2),
                              "lastfm": (512, 16)}.get(dataset, (32, 1))
        self.neighbors = length - 1
        self.config = dict(max_input_sequence_length=length, patch_size=self.patch,
                           time_feat_dim=100, channel_embedding_dim=50, num_heads=2,
                           num_layers=2, dropout=.2 if dataset == "reddit" else .1)
        zeros = np.zeros((1, 172), dtype=np.float32)
        backbone = DyGFormer(zeros, zeros, self, device=device, **self.config)
        backbone.neighbor_co_occurrence_encoder.count_nodes_appearances = (
            lambda src_padded_nodes_neighbor_ids, dst_padded_nodes_neighbor_ids:
            count_appearances(src_padded_nodes_neighbor_ids, dst_padded_nodes_neighbor_ids, device))
        self.model = torch.nn.Sequential(backbone, MergeLayer(172, 172, 172, 1)).to(device)

    def reset(self, history):
        self.history = history
        self.observe([], 0, 1)

    def observe(self, indexed, timestamp, size):
        model = self.model[0]
        model.node_raw_features = model.node_raw_features[:1].expand(size, -1)
        self.recent = {}

    def get_all_first_hop_neighbors(self, node_ids, node_interact_times):
        neighbors, edges, times = [], [], []
        for node, cutoff in zip(node_ids, node_interact_times):
            key = (node, cutoff)
            if key not in self.recent:
                row = self.history.rows.get(node, ())
                end = bisect_left(row, (int(cutoff),))
                recent = np.asarray(row[max(0, end - self.neighbors):end], dtype=np.int64).reshape(-1, 2)
                self.recent[key] = (recent[:, 1], np.zeros(len(recent), dtype=np.int64),
                                    recent[:, 0].astype(np.float32))
            n, e, t = self.recent[key]
            neighbors.append(n)
            edges.append(e)
            times.append(t)
        return neighbors, edges, times

    def groups(self, pairs):
        # Author padding is per side and unmasked. Only batch equal patch counts.
        groups = defaultdict(list)
        for i, (u, v) in enumerate(pairs):
            key = tuple(min(len(self.history.rows.get(n, ())), self.neighbors) // self.patch
                        for n in (u, v))
            groups[key].append(i)
        return groups.values()

    def pair_logits(self, pairs):
        backbone, decoder = self.model
        indices, predictions = [], []
        for group in self.groups(pairs):
            u, v = pairs[group].T
            times = np.full(len(group), self.history.t + 2, dtype=np.float32)
            # The joint transformer has no positional or side embedding: swapping
            # the two sequences permutes its outputs. Only the decoder is ordered.
            left, right = backbone.compute_src_dst_node_temporal_embeddings(u, v, times)
            predictions.append((decoder(left, right) + decoder(right, left)) * .5)
            indices.extend(group)
        return torch.cat(predictions).flatten()[np.argsort(indices)]
