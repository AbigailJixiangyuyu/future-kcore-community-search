"""Train streaming Zebra on the chronological training and validation prefixes."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from datasets.baseline_split import CURRENT_SPLIT, training_boundaries
from datasets.dataset_names import FORMAL_WINDOWS
from scripts.baseline_calibration import file_hash
from third_party.Zebra.evaluation.evaluation import eval_edge_prediction
from third_party.Zebra.inference import DEFAULT_MODEL_CONFIG, build_model
from third_party.Zebra.utils.preprocess_time_slices import build_zebra_dataset
from third_party.Zebra.utils.util import EarlyStopMonitor, RandEdgeSampler
from training.baselines.stopping import Stopping


def interactions(frame):
    return SimpleNamespace(sources=frame.u.to_numpy(), destinations=frame.i.to_numpy(),
                           timestamps=frame.ts.to_numpy(), edge_idxs=frame.idx.to_numpy(),
                           n_interactions=len(frame))


def train(slices, dataset, output, epochs=50, device="cuda:0"):
    torch.manual_seed(0)
    np.random.seed(0)
    output.mkdir(parents=True, exist_ok=False)
    folder, metadata = build_zebra_dataset(slices, dataset, output)
    n = metadata["snapshot_count"]
    train_end, fit_end = training_boundaries(n)
    events = folder / f"ml_{dataset}.csv"
    frame = pd.read_csv(events)
    # Zebra timestamps are one-based; both snapshot boundaries are inclusive.
    train_stop, fit_stop = frame.ts.searchsorted([train_end + 1, fit_end + 1], side="right")
    training = interactions(frame.iloc[:train_stop])
    validation = interactions(frame.iloc[train_stop:fit_stop])
    model = build_model(frame, DEFAULT_MODEL_CONFIG, torch.device(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = torch.nn.BCELoss()
    sampler = RandEdgeSampler(training.sources, training.destinations)
    val_sampler = RandEdgeSampler(frame.u.values[:fit_stop], frame.i.values[:fit_stop], seed=0)
    policy = Stopping.configured("ap", 5)
    stopper = EarlyStopMonitor(max_round=5)
    batch_size = 200
    checkpoint = output / "best.pt"
    info = dict(method="Zebra", dataset=dataset, snapshot_count=n, split_rule=CURRENT_SPLIT,
                train_end_t=train_end, fit_end_t=fit_end, first_test_target_t=fit_end + 1,
                seed=0, batch_size=batch_size, epochs=epochs, patience=policy.patience, lr=1e-4,
                config=DEFAULT_MODEL_CONFIG, manifest_sha256=file_hash(slices / "metadata.json"))
    print(json.dumps(info), flush=True)
    for epoch in range(epochs):
        model.train()
        model.reset_timer()
        model.memory.__init_memory__()
        model.embedding_module.reset_tppr()
        for start in range(0, train_stop, batch_size):
            rows = slice(start, start + batch_size)
            src = training.sources[rows]
            _, negatives = sampler.sample(len(src))
            optimizer.zero_grad()
            pos, neg = model.compute_edge_probabilities(
                src, training.destinations[rows], negatives, training.timestamps[rows],
                training.edge_idxs[rows], model.n_neighbors, train=True)
            loss = criterion(pos, torch.ones_like(pos)) + criterion(neg, torch.zeros_like(neg))
            loss.backward()
            optimizer.step()
            if start % 100000 == 0:
                print(f"Zebra epoch={epoch+1} examples={start+len(src)}/{train_stop}", flush=True)
        model.embedding_module.fill_tppr(training.sources, training.destinations,
                                         training.timestamps, training.edge_idxs, epoch > 0)
        ap, auc, _ = eval_edge_prediction(model, val_sampler, validation,
                                          model.n_neighbors, batch_size)
        if not np.isfinite([ap, auc]).all():
            raise ValueError("non-finite Zebra validation metrics")
        print(f"Zebra epoch={epoch+1} val_ap={ap:.7f} val_auc={auc:.7f}", flush=True)
        if policy.progress:
            improved = policy.update(ap)
            best_epoch = policy.best_epoch
        else:
            stop = stopper.early_stop_check(ap)
            best_epoch = stopper.best_epoch + 1
            improved = epoch + 1 == best_epoch
        if improved:
            pending = output / "pending.pt"
            torch.save(dict(info, epoch=epoch + 1, val_ap=float(ap), weights=model.state_dict()),
                       pending)
            pending.replace(checkpoint)
        sidecar = dict(info, best_epoch=best_epoch, completed_epochs=epoch + 1)
        pending_info = output / "pending.json"
        pending_info.write_text(json.dumps(sidecar, indent=2) + "\n")
        pending_info.replace(output / "best.pt.split.json")
        if policy.progress:
            stop = policy.finish_epoch()
        if stop:
            break
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slices", type=Path)
    parser.add_argument("--dataset", choices=tuple(FORMAL_WINDOWS), required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    train(args.slices, args.dataset, args.output_dir, args.epochs)
