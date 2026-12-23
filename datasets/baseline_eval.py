"""Validate the persisted, shared community test cohort for baselines."""

from pathlib import Path
import hashlib
import json

from datasets.baseline_split import test_start_t, training_boundaries
from datasets.community_eval_builder import load_community_eval_dataset, sample_qk_coreness_weighted
from datasets.dataset_builder import DATASET_VALID_KS, TARGET_KS, build_snapshots, load_time_slice_manifest


def evaluation_start_t(snapshot_count):
    """First current snapshot in the final 15% evaluation window."""
    start = int(snapshot_count * 0.85)
    if not test_start_t(snapshot_count) <= start < snapshot_count - 1:
        raise ValueError("final 15% contains no next-snapshot queries")
    return start


def evaluation_window(snapshot_count, split, start_t=None):
    if split == "validation":
        train_end, val_end = training_boundaries(snapshot_count)
        first, last = train_end, val_end - 1
    elif split == "test":
        first, last = evaluation_start_t(snapshot_count), snapshot_count - 2
    else:
        raise ValueError("unknown evaluation split: " + split)
    start = first if start_t is None else start_t
    if not first <= start <= last:
        raise ValueError(f"start_t must be in the {split} input window {first}..{last}")
    return start, last


def load_validation_samples(slices_dir, manifest):
    start, end = evaluation_window(len(manifest["slices"]), "validation")
    dataset = manifest["dataset"]
    snapshots = build_snapshots(slices_dir)[0]
    return sample_qk_coreness_weighted(
        snapshots, start, DATASET_VALID_KS.get(dataset, TARGET_KS),
        dataset_name=dataset, cache_dir=Path(slices_dir) / "sample_cache", end_t=end,
        verbose=False,
    )


def query_set_sha256(samples):
    queries = sorted((int(s["query"]), int(s["k"]), int(s["t"])) for s in samples)
    return hashlib.sha256(json.dumps(queries).encode("ascii")).hexdigest()


def non_empty_samples(samples):
    """Select the shared evaluation cohort without empty ground truth."""
    return [sample for sample in samples if sample["community"]]


def load_test_samples(slices_dir, snapshot_count, path=None):
    slices_dir = Path(slices_dir)
    manifest = load_time_slice_manifest(slices_dir)
    if len(manifest["slices"]) != snapshot_count:
        raise ValueError("snapshot count differs from slice manifest")
    expected = slices_dir / "community_eval" / (manifest["dataset"] + ".pkl")
    if path is not None and Path(path).resolve() != expected.resolve():
        raise ValueError("evaluation must use the shared community_eval pickle")
    data = load_community_eval_dataset(expected)
    if data["metadata"]["time_slice_config"] != {
        "step_seconds": manifest["step_seconds"],
        "window_seconds": manifest["window_seconds"],
    } or data["metadata"]["valid_ks"] != [3, 4, 5, 6, 7]:
        raise ValueError("community evaluation metadata does not match slices")
    samples = data["samples"]
    start = test_start_t(snapshot_count)
    seen = set()
    if not samples:
        raise ValueError("community evaluation set is empty")
    for sample in samples:
        q, k, t = (int(sample[field]) for field in ("query", "k", "t"))
        if (not start <= t < snapshot_count - 1 or k not in range(3, 8)
                or (q, k, t) in seen or (sample["community"] and q not in sample["community"])):
            raise ValueError("invalid or duplicate held-out community query")
        seen.add((q, k, t))
    return samples
