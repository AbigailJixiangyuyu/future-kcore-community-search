"""Train one independent author model per invocation."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from datasets.baseline_split import CURRENT_SPLIT, LEGACY_SPLIT, training_boundaries
from datasets.dataset_builder import build_snapshots
from methods.temporal_links import SnapshotLinks, canonical_edges
from methods.baseline_names import AUTHOR_MODELS


def examples(edges, ids, rng):
    """Sample 1:1 among known nodes, excluding self pairs and target positives."""
    positives = [(u, v) for u, v in edges if u in ids and v in ids]
    n = len(ids)
    if not positives or len(positives) == n * (n - 1) // 2:
        return None
    nodes = np.fromiter(ids, dtype=np.int64)
    forbidden = set(positives)
    negatives = []
    while len(negatives) < len(positives):
        size = max(32, 2 * (len(positives) - len(negatives)))
        candidates = rng.choice(nodes, size=(size, 2))
        candidates.sort(axis=1)
        negatives.extend((u, v) for u, v in candidates if u != v and (u, v) not in forbidden)
    pairs = np.asarray(positives + negatives[:len(positives)], dtype=np.int64)
    labels = np.zeros(len(pairs), dtype=np.float32)
    labels[:len(positives)] = 1
    order = rng.permutation(len(pairs))
    return pairs[order], labels[order]


def run_epoch(link, optimizer, train_end, fit_end, batch_size, seed, epoch):
    link.reset()
    sums = {"train": 0., "val": 0.}
    counts = {"train": 0, "val": 0}
    for t in range(fit_end + 1):
        edges = canonical_edges(link.snapshots[t])
        training = t <= train_end
        phase = "train" if training else "val"
        link.model.train(training)
        rng = np.random.default_rng([seed, t, epoch if training else 0])
        sample = examples(edges, link.history.ids, rng)
        if sample is not None:
            pairs, labels = sample
            if link.method == "dygformer":
                order = link.ordered_batches(pairs)
                pairs, labels = pairs[order], labels[order]
            if training:
                optimizer.zero_grad()
            with torch.set_grad_enabled(training):
                targets = torch.as_tensor(labels, device=next(link.model.parameters()).device)
                for start in range(0, len(labels), batch_size):
                    end = start + batch_size
                    logits = link.logits(pairs[start:end])
                    loss = binary_cross_entropy_with_logits(logits, targets[start:end], reduction="sum")
                    if training:
                        # TGN's GRU update is shared by all batches of this target.
                        (loss / len(labels)).backward(
                            retain_graph=link.method == "tgn" and end < len(labels))
                    sums[phase] += loss.item()
            counts[phase] += len(labels)
            if training:
                optimizer.step()
        # Reveal the target only after every prediction for this timestamp.
        with torch.set_grad_enabled(t < train_end):
            link.observe(edges)
        if t == train_end or t == fit_end or (t + 1) % 10 == 0:
            print(f"{link.method} epoch={epoch} phase={phase} snapshot={t}/{fit_end} "
                  f"examples={counts[phase]}", flush=True)
    if not all(counts.values()):
        raise ValueError("need known-node links and nonedges in both training and validation")
    return {phase: sums[phase] / counts[phase] for phase in counts}


def train(method, snapshots, output, *, device, epochs=50, batch_size=128, seed=42,
          split_rule=CURRENT_SPLIT, dataset=None):
    train_end, fit_end = training_boundaries(len(snapshots), split_rule)
    torch.manual_seed(seed)
    train_nodes = None
    if method == "graphmixer":
        train_nodes = len({n for t in range(train_end + 1)
                           for edge in canonical_edges(snapshots[t]) for n in edge})
    link = SnapshotLinks(method, snapshots, device, dataset=dataset, train_nodes=train_nodes)
    optimizer = torch.optim.Adam(link.parameters().values(), lr=1e-4)
    output.mkdir(parents=True, exist_ok=False)
    best, best_epoch = float("inf"), 0
    for epoch in range(1, epochs + 1):
        loss = run_epoch(link, optimizer, train_end, fit_end, batch_size, seed, epoch)
        print(method, epoch, loss, flush=True)
        if not all(np.isfinite(value) for value in loss.values()):
            raise ValueError("non-finite loss")
        if loss["val"] < best:
            best, best_epoch = loss["val"], epoch
            torch.save({
                "method": method, "revision": link.adapter.revision,
                "dataset": dataset, "config": getattr(link.adapter, "config", {}),
                "layers": link.adapter.layers, "neighbors": link.adapter.neighbors,
                "seed": seed, "epoch": epoch, "loss": loss, "batch_size": batch_size,
                "snapshot_count": len(snapshots), "split_rule": split_rule,
                "train_end_t": train_end, "fit_end_t": fit_end,
                "history_sha256": link.history.digest.hexdigest(),
                "weights": {k: v.detach().cpu() for k, v in link.parameters().items()},
            }, output / "pending.pt")
            os.replace(output / "pending.pt", output / "best.pt")
        elif epoch - best_epoch >= 5:
            break
    return output / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=AUTHOR_MODELS)
    parser.add_argument("--dataset")
    parser.add_argument("slices_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--split-rule", choices=(CURRENT_SPLIT, LEGACY_SPLIT), default=CURRENT_SPLIT)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) <= 0 or args.seed < 0:
        parser.error("expected positive epochs/batch size and nonnegative seed")
    snapshots = build_snapshots(args.slices_dir)[0]
    train(args.method, snapshots, args.output_dir, device=args.device, epochs=args.epochs,
          batch_size=args.batch_size, seed=args.seed, split_rule=args.split_rule,
          dataset=args.dataset or args.slices_dir.parents[1].name)


if __name__ == "__main__":
    main()
