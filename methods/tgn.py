"""Snapshot interface to the TGN authors' TGN-attn with GRU node memory."""

import numpy as np
import torch

from third_party.TGN.model.tgn import TGN


class TGNLinks:
    revision = "d55bbe678acabb9fc3879c408fd1f2e15919667c"
    layers = 1
    neighbors = 10

    def __init__(self, history, device):
        zeros = np.zeros((1, 172), dtype=np.float32)
        self.model = TGN(
            history, zeros, zeros, device, n_layers=self.layers, n_heads=2,
            n_neighbors=self.neighbors, use_memory=True, memory_dimension=172,
            embedding_module_type="graph_attention", memory_updater_type="gru",
            aggregator_type="last", message_function="identity",
        ).to(device)
        self.reset(history)

    def reset(self, history):
        self.model.set_neighbor_finder(history)
        self.model.n_nodes = self.model.memory.n_nodes = 1
        self.model.memory.__init_memory__()
        self.live_memory = self.model.memory.memory

    def observe(self, edges, timestamp, size):
        model = self.model
        bank = model.memory
        if size > bank.n_nodes:
            extra = size - bank.n_nodes
            bank.memory = torch.nn.Parameter(
                torch.nn.functional.pad(bank.memory, (0, 0, 0, extra)), requires_grad=False)
            bank.last_update = torch.nn.Parameter(
                torch.nn.functional.pad(bank.last_update, (0, extra)), requires_grad=False)
            model.n_nodes = bank.n_nodes = size
            model.embedding_module.node_features = model.node_raw_features.expand(size, -1)

        # All edges have the same time. Keep the last partner per node in
        # canonical order, as in TGN's source-then-destination last aggregator.
        last = dict(edges)
        last.update((v, u) for u, v in edges)
        if not last:
            self.live_memory = bank.memory
            return
        src = np.fromiter(last.keys(), dtype=np.int64)
        dst = np.fromiter(last.values(), dtype=np.int64)
        nodes, messages = model.get_raw_messages(
            src, None, dst, None, np.full(len(src), timestamp, dtype=np.float32),
            np.zeros(len(src), dtype=np.int64))
        self.live_memory, updated = model.get_updated_memory(nodes, messages)
        # Truncate backpropagation at the snapshot boundary. Keep the current
        # update differentiable for scoring the next target, including the GRU.
        bank.memory = torch.nn.Parameter(self.live_memory.detach(), requires_grad=False)
        bank.last_update = torch.nn.Parameter(updated.detach(), requires_grad=False)

    def embeddings(self, nodes, times):
        # compute_edge_probabilities would store the proposed edges as messages.
        return self.model.embedding_module.compute_embedding(
            memory=self.live_memory, source_nodes=nodes, timestamps=times,
            n_layers=self.layers, n_neighbors=self.neighbors)
