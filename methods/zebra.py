"""Adapt Zebra's one-based, streaming replay to next-snapshot queries."""

import csv
import json
from pathlib import Path

import numpy as np

from datasets.baseline_split import CURRENT_SPLIT, training_boundaries
from scripts.baseline_calibration import file_hash


def verify_checkpoint(checkpoint, slices, dataset, count):
    """Check the split record without reading weights or replay files."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    info = json.loads(checkpoint.with_suffix(".pt.split.json").read_text())
    train, fit = training_boundaries(count)
    expected = dict(method="Zebra", dataset=dataset, snapshot_count=count,
                    train_end_t=train, fit_end_t=fit, first_test_target_t=fit + 1,
                    split_rule=CURRENT_SPLIT,
                    manifest_sha256=file_hash(Path(slices) / "metadata.json"))
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("Zebra checkpoint, source manifest or split mismatch")
    return info


class ZebraLinks:
    def __init__(self, snapshots, spec, device):
        from third_party.Zebra.inference import ZebraLinkPredictor

        checkpoint, dataset = Path(spec["checkpoint"]), spec["dataset"]
        info = verify_checkpoint(checkpoint, spec["slices_dir"], dataset, len(snapshots))
        self.snapshots = snapshots
        self.train_end_t, self.fit_end_t = info["train_end_t"], info["fit_end_t"]
        with (checkpoint.parent / dataset / "node_mapping.csv").open() as f:
            self.ids = {int(r["original_id"]): int(r["zebra_id"]) for r in csv.DictReader(f)}
        expected = {key: info[key] for key in (
            "method", "dataset", "snapshot_count", "split_rule", "train_end_t",
            "fit_end_t", "first_test_target_t", "manifest_sha256", "config",
        )}
        expected["epoch"] = info["best_epoch"]
        self.runtime = ZebraLinkPredictor(
            dataset, checkpoint, device, info["config"], expected_metadata=expected,
        )

    def initialize_time(self, t):
        if not self.runtime.current_timestamp <= t + 1 < len(self.snapshots):
            raise ValueError("invalid or backwards query time")
        self.runtime.replay_until(t + 1)

    def prepare_time(self, t):
        if t < self.fit_end_t:
            raise ValueError("query precedes fit_end_t")
        self.initialize_time(t)

    def score_edges(self, pairs, *, target_t, batch_size):
        if target_t <= self.fit_end_t or target_t != self.runtime.current_timestamp:
            raise ValueError("prepare history through target_t - 1 first")
        return self._predict(pairs, batch_size)

    def _predict(self, pairs, batch_size):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if batch_size < 1 or np.any(pairs[:, 0] == pairs[:, 1]):
            raise ValueError("expected positive batch size and non-self pairs")
        scores = np.empty(len(pairs), dtype=np.float32)
        for start in range(0, len(pairs), batch_size):
            nodes, inverse = np.unique(pairs[start:start + batch_size], return_inverse=True)
            encoded = self.runtime.encode_nodes([self.ids[x] for x in nodes],
                                                self.runtime.current_timestamp + 1)
            left, right = inverse.reshape(-1, 2).T
            values = self.runtime.score_undirected_embeddings(encoded[left], encoded[right])
            scores[start:start + len(values)] = values.cpu().numpy()
        return scores
