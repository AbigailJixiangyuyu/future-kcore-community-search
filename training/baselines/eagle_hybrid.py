"""Prepare the Time component of EAGLE on train/validation events."""

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd


from datasets.dataset_builder import load_slice_edges, load_time_slice_manifest
from datasets.baseline_split import CURRENT_SPLIT, training_boundaries


def prepare_run(name, slices_dir, eagle_root, output_root, epochs, patience=5):
    manifest = load_time_slice_manifest(slices_dir)
    train_end_t, fit_end_t = training_boundaries(len(manifest["slices"]))
    output_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(
        prefix="{}-{}-".format(name, datetime.now().strftime("%Y%m%d_%H%M%S")),
        dir=str(output_root),
    ))
    csv_path = run / "snapshot_events.csv"
    counts, sources, destinations = [], [], []
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("u", "v", "ts"))
        for t, info in enumerate(manifest["slices"][:fit_end_t + 1]):
            if info["index"] != t:
                raise ValueError("Snapshot indices must be consecutive from zero")
            edges = sorted({
                (min(u, v), max(u, v))
                for u, v in load_slice_edges(slices_dir, manifest, info) if u != v
            })
            counts.append(len(edges))
            writer.writerows((u, v, t + 1) for u, v in edges)
            sources.extend(u for u, _ in edges)
            destinations.extend(v for _, v in edges)
    val_time, test_time = train_end_t + 1, fit_end_t + 1
    train_events = sum(counts[:val_time])
    val_events = sum(counts[val_time:])
    if not train_events or not val_events:
        raise ValueError("Nonempty chronological train/validation splits required")
    # Match the external loader's shared-ID factorization for reproducibility.
    _, ids = pd.factorize(np.asarray(sources + destinations, dtype=np.int64), sort=False)
    with (run / "training_node_mapping.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("original_id", "training_id"))
        writer.writerows((int(node), index) for index, node in enumerate(ids))

    config = dict(branch="paper_hybrid", structure_topk=100, alpha=0.9, beta=0.8,
                  time_topk=15, time_channels=100, num_layers=1, yita=None,
                  fit_end_t=fit_end_t)
    (run / "inference_config.json").write_text(json.dumps(config, indent=2) + "\n")
    dataset_name = name + "-snapshot"
    checkpoint = run / "saved_time_models" / "learn_time" / dataset_name / (
        "topk_15_flag_last_lr_0.001_wd_5e-05_bs_200.pth"
    )
    command = [
        sys.executable, "-u", str(eagle_root / "link_prediction/train_time.py"),
        "--dataset_name", dataset_name, "--data_path", str(csv_path),
        "--split-times", str(val_time), str(test_time),
        "--gpu", "0", "--topk", "15", "--topk_sample_flag", "last",
        "--hidden_dims", "100", "--num_layers", "1", "--batch_size", "200",
        "--num_epochs", str(epochs), "--patience", str(patience),
        "--lr", "0.001", "--weight_decay", "5e-5", "--seed", "2024",
        "--train_only",
    ]
    metadata = dict(
        dataset=manifest["dataset"], slices_dir=str(slices_dir), protocol="eagle_snapshot_v1",
        snapshot_count=len(manifest["slices"]), snapshot_edge_counts=counts,
        events=sum(counts), nodes=len(ids),
        destination_nodes=len(set(destinations)),
        train_events=train_events, val_events=val_events,
        split_rule=CURRENT_SPLIT,
        train_end_t=train_end_t, test_start_t=fit_end_t,
        val_time=float(val_time), test_time=float(test_time), fit_end_t=fit_end_t,
        first_test_target_t=fit_end_t + 1,
        time_unit="snapshot_index", history_policy="strictly_before_target_snapshot",
        source_manifest_sha256=hashlib.sha256((slices_dir / "metadata.json").read_bytes()).hexdigest(),
        checkpoint=str(checkpoint), command=command,
        inference_config=str(run / "inference_config.json"),
        log=str(run / "train.log"), run_dir=str(run), status="prepared",
        hybrid_calibrated=False,
    )
    (run / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return run, metadata


if __name__ == "__main__":
    # The queued wrapper has already initialized and checked the selected GPU.
    import os
    import runpy
    from training.baselines.stopping import PATIENCE

    dataset, slices, parent = sys.argv[1:]
    root = Path(__file__).resolve().parents[2]
    run, metadata = prepare_run(dataset, Path(slices), root / "third_party/EAGLE",
                                Path(parent), 50, patience=PATIENCE)
    os.chdir(run)
    sys.argv = metadata["command"][2:]
    sys.path.insert(0, str(Path(sys.argv[0]).parent))
    print("EAGLE training", sys.argv, flush=True)
    runpy.run_path(sys.argv[0], run_name="__main__")
