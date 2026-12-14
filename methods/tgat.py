"""Snapshot interface to the TGAT authors' TGAN (their original class name)."""

import numpy as np
import torch

from third_party.TGAT.module import TGAN


class TGAT:
    revision = "66b2ccdd6d466f342900d8837c21224a49eda7e5"
    layers = 2
    neighbors = 20

    def __init__(self, history, device):
        zeros = np.zeros((1, 172), dtype=np.float32)
        self.model = TGAN(history, zeros, zeros, num_layers=self.layers,
                          n_head=2, agg_method="attn", use_time="time").to(device)
        # This dataset has no node or edge attributes.
        self.model.n_feat_th.requires_grad_(False)
        self.model.e_feat_th.requires_grad_(False)

    def reset(self, history):
        self.model.ngh_finder = history

    def observe(self, edges, timestamp, size):
        # All known nodes use the same frozen zero feature, but distinct histories.
        features = self.model.n_feat_th.expand(size, -1)
        self.model.node_raw_embed = torch.nn.Embedding.from_pretrained(features, padding_idx=0)

    def embeddings(self, nodes, times):
        return self.model.tem_conv(nodes, times, self.layers, self.neighbors)
