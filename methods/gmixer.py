"""Snapshot inputs for CongWeilin/GraphMixer's standalone Mixer_per_node."""

from collections import defaultdict, deque

import numpy as np
import torch
from torch.nn import functional as F

from third_party.GraphMixer.model import Mixer_per_node


class GraphMixer:
    revision = "c84f1e0bee4eed848872a966b8166d741e240713"
    layers = 1

    def __init__(self, history, device, dataset, train_nodes):
        self.device = device
        self.neighbors = 20 if dataset == "mooc" else 10
        self.train_nodes = train_nodes
        self.config = dict(train_nodes=train_nodes, max_edges=50, structure_window=2000,
                           hidden=100, edge_features=0, structure_hops=1)
        # Dense IDs are assigned in first-observation order; column zero is UNK.
        self.model = Mixer_per_node(
            dict(per_graph_size=50, time_channels=100, input_channels=0,
                 hidden_channels=100, out_channels=100, num_layers=1),
            dict(dim_in_time=100, dim_in_node=train_nodes + 1),
        ).to(device)
        self.reset(history)

    def reset(self, history):
        self.history = history
        self.window = deque(maxlen=self.config["structure_window"])
        self.adj = defaultdict(set)

    def observe(self, indexed, timestamp, size):
        self.window.extend(indexed)
        self.adj.clear()
        for u, v in self.window:
            self.adj[u].add(v)
            self.adj[v].add(u)

    def inputs(self, nodes):
        deltas, positions, rows, columns, weights = [], [], [], [], []
        for i, node in enumerate(nodes):
            recent = self.history.rows.get(node, ())[-self.neighbors:]
            for j, (ts, _) in enumerate(reversed(recent)):
                deltas.append(self.history.t + 2 - ts)
                positions.append(i * self.config["max_edges"] + j)
            neighbors = self.adj.get(node, ())
            rows.append(i)
            columns.append(node)
            weights.append(1.)
            for other in sorted(neighbors):
                rows.append(i)
                columns.append(other)
                weights.append(1. / len(neighbors))
        features = torch.empty((len(deltas), 0), device=self.device)
        times = torch.tensor(deltas, device=self.device, dtype=torch.float32)
        inds = torch.tensor(positions, device=self.device, dtype=torch.long)
        indices = torch.tensor([rows, columns], device=self.device, dtype=torch.long)
        indices[1].masked_fill_(indices[1] > self.train_nodes, 0)
        values = torch.tensor(weights, device=self.device)
        # (I + D^-1 A) applied to one-hot features, only for requested rows.
        sparse = torch.sparse_coo_tensor(indices, values, (len(nodes), self.train_nodes + 1))
        return (features, times, len(nodes), inds), sparse

    def pair_logits(self, pairs):
        nodes, inverse = np.unique(pairs, return_inverse=True)
        inputs, structure = self.inputs(nodes)
        encoded = self.model.base_model(*inputs)
        decoder = self.model.edge_predictor

        def project(layer):
            width = encoded.size(1)
            temporal = F.linear(encoded, layer.weight[:, :width], layer.bias)
            return temporal + torch.sparse.mm(structure, layer.weight[:, width:].T)

        src, dst = project(decoder.src_fc), project(decoder.dst_fc)
        left, right = torch.as_tensor(inverse.reshape(-1, 2).T, device=self.device)
        forward = decoder.out_fc(torch.relu(src[left] + dst[right]))
        reverse = decoder.out_fc(torch.relu(src[right] + dst[left]))
        return ((forward + reverse) * .5).flatten()
