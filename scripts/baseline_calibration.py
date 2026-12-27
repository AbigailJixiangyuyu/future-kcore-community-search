"""Fit a decision threshold on validation targets only, never on test queries."""

import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np

from datasets.baseline_split import CURRENT_SPLIT, training_boundaries
from methods.baseline_names import AUTHOR_MODELS, FORMAL
from scripts.full_graph_edge_f1 import sample_pairs, _undirected_edges


PROTOCOL = "snapshot_validation_macro_f1_v1"
FAST_PROTOCOL = "validation_stratified_full_graph_macro_f1_v1"
REVIEW_PROTOCOL = "validation_activity_stratified_full_graph_macro_f1_v2"
LAMBDAS = (.001, .01, .1, 1., 10., 100.)
SEED = 42
PAIR_LIMIT = 1000


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calibration_path(spec):
    return Path(spec["checkpoint"]).parent / "calibration.json"


def binding(spec, protocol=PROTOCOL):
    manifest = json.loads((Path(spec["slices_dir"]) / "metadata.json").read_text())
    count = len(manifest["slices"])
    train, fit = training_boundaries(count)
    prefix = json.dumps(manifest["slices"][:fit + 1], sort_keys=True).encode()
    if protocol == PROTOCOL:
        plan = dict(pairs_per_class=PAIR_LIMIT)
    elif protocol in (FAST_PROTOCOL, REVIEW_PROTOCOL):
        n = min(6, fit - train)
        plan = dict(
            targets=[train + 1 + (2 * i + 1) * (fit - train) // (2 * n) for i in range(n)],
            stratum_limits=[1024, 1024, 2048 if spec["dataset"] in ("Email", "Reddit", "LastFM") else 6144],
            strata=["positive", "historical_negative", "unlinked_negative"],
            replicates=["selection", "check"],
        )
        if protocol == REVIEW_PROTOCOL:
            # Strata follow the two endpoints' degrees at target - 1, ordered
            # as 00, 01, 02, 11, 12, 22. No future activity informs the bins.
            plan["strata"] = plan["strata"][:2] + [
                f"unlinked_{i}{j}" for i in range(3) for j in range(i, 3)]
            plan["degree_cutpoints"] = [1, 5]
            plan["stratum_limits"] = {
                "Email": [4096, 16384] + [262144] * 6,
                "Reddit": [4096, 8192, 4096, 8192, 4096, 24576, 16384, 8192],
            }.get(spec["dataset"], [4096, 16384, 262144] + [65536] * 5)
    else:
        raise ValueError("unknown validation protocol")
    return dict(protocol=protocol, method=spec["method"], dataset=spec["dataset"],
                checkpoint_sha256=file_hash(spec["checkpoint"]),
                config_sha256=file_hash(spec["config"]) if "config" in spec else None,
                prefix_sha256=hashlib.sha256(prefix).hexdigest(), snapshot_count=count,
                train_end_t=train, fit_end_t=fit, split_rule=CURRENT_SPLIT,
                seed=SEED + int(protocol == REVIEW_PROTOCOL), **plan)


def read_calibration(spec):
    path = calibration_path(spec)
    if not path.is_file():
        raise ValueError("missing calibration.json; run scripts.evaluate_baselines_two_stage first")
    record = json.loads(path.read_text())
    expected = binding(spec, record.get("protocol"))
    if any(record.get(k) != value for k, value in expected.items()):
        raise ValueError("calibration does not match model, data or split")
    if record["protocol"] in (FAST_PROTOCOL, REVIEW_PROTOCOL):
        if ([s["target_t"] for s in record["samples"]] != expected["targets"]
                or not 0 <= record["validation_f1"] <= 1
                or not 0 <= record["check_f1"] <= 1):
            raise ValueError("invalid stratified validation result")
    threshold = record["threshold"]
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("invalid calibration threshold")
    if spec["method"] == "EAGLE":
        if record.get("lambda") not in LAMBDAS:
            raise ValueError("invalid calibrated lambda")
    elif threshold > 1:
        raise ValueError("probability threshold exceeds one")
    return record


def calibration_matches_result(record, result):
    return (result.get("threshold_calibrated") is True
            and result.get("calibrated_checkpoint_sha256") == record["checkpoint_sha256"]
            and result.get("threshold") == record["threshold"]
            and result.get("lambda") == record.get("lambda")
            and result.get("validation_f1") == record["validation_f1"])


def best_threshold(samples):
    """Sweep distinct observed scores, aggregating per-snapshot F1 increments."""
    scores, changes = [], []
    for values, truth in samples:
        if not np.isfinite(values).all():
            raise ValueError("non-finite validation scores")
        order = np.argsort(-values)
        tp = np.cumsum(truth[order])
        f1 = 2. * tp / (tp[-1] + np.arange(1, len(order) + 1))
        scores.append(values[order])
        changes.append(np.diff(f1, prepend=0.))
    unique, inverse = np.unique(np.concatenate(scores), return_inverse=True)
    deltas = np.bincount(inverse, weights=np.concatenate(changes))
    means = np.cumsum(deltas[::-1]) / len(samples)
    # Ties favor the higher cutoff; ignore cumulative roundoff.
    index = int(np.argmax(means.round(12)))
    return float(unique[::-1][index]), float(np.clip(means[index], 0., 1.))


def _validation_scores(method, link, pairs, batch_size):
    import torch
    if method == "EAGLE":
        # Bound validation memory by the inference batch size even on large draws.
        parts = [link.paper_components(pairs[i:i + batch_size])
                 for i in range(0, len(pairs), batch_size)]
        intercept, slope = (np.concatenate(column) for column in zip(*parts))
        return {x: intercept + np.float32(x) * slope for x in LAMBDAS}
    if method in AUTHOR_MODELS or method == "Zebra":
        return {None: link._predict(pairs, batch_size)}
    from methods.tfwave import load_runtime
    runtime = load_runtime()
    with torch.no_grad():
        return {None: np.concatenate([
            runtime.edge_logits(link.model, link.history, pairs[i:i + batch_size]).sigmoid().cpu().numpy()
            for i in range(0, len(pairs), batch_size)])}


def validation_samples(snapshots, link, method, train_end, fit_end, batch_size):
    known, history, records, rows = set(), set(), [], []
    for t in range(fit_end):
        link.initialize_time(t)
        known.update(map(int, snapshots[t]["core_dict"]))
        history.update(_undirected_edges(snapshots[t]["edge_list"]))
        if t < train_end:
            continue
        nodes = np.asarray(sorted(known), dtype=np.int64)
        sample = sample_pairs(nodes, snapshots[t + 1]["edge_list"], history,
                              PAIR_LIMIT, random.Random(f"{SEED}:{t}"), allow_smaller=True)
        if sample is None:
            records.append(dict(target_t=t + 1, skipped="no balanced sample"))
            continue
        indices, positives, metadata = sample
        pairs = nodes[indices]
        truth = np.asarray([tuple(pair) in positives for pair in pairs])
        scores = _validation_scores(method, link, pairs, batch_size)
        rows.append((scores, truth))
        records.append(dict(target_t=t + 1, per_class=len(positives), **metadata))
    if not rows:
        raise ValueError("no usable validation snapshots")
    return rows, records


def load_validation_predictor(spec, device, record):
    from community.evaluation import load_link_predictor
    method = spec["method"]
    if method not in FORMAL:
        raise ValueError("validation calibration requires a formal model")
    manifest_path = Path(spec["slices_dir"]) / "metadata.json"
    train, fit = record["train_end_t"], record["fit_end_t"]
    snapshots, link = load_link_predictor({**spec, "lambda": 1.}, device=device)
    if method in AUTHOR_MODELS or method == "Zebra":
        boundaries = (link.train_end_t, link.fit_end_t)
    elif method == "TFWave":
        boundaries = (link.training_metadata["train_end_t"], link.fit_end_t)
    else:
        run = json.loads(Path(spec["config"]).with_name("run.json").read_text())
        boundaries = (run["train_end_t"], link.config.fit_end_t)
        if (Path(run["checkpoint"]).resolve() != Path(spec["checkpoint"]).resolve()
                or run["source_manifest_sha256"] != file_hash(manifest_path)):
            raise ValueError("EAGLE checkpoint or source manifest mismatch")
    if boundaries != (train, fit) or len(snapshots) != record["snapshot_count"]:
        raise ValueError("validation requires the current 70/15/15 training split")
    return snapshots, link


def calibrate(spec, device):
    from community.evaluation import BATCH_SIZES
    from scripts.evaluate_communities import _write_json
    method = spec["method"]
    inputs = [Path(spec["checkpoint"]), Path(spec["slices_dir"]) / "metadata.json"]
    if "config" in spec:
        inputs.append(Path(spec["config"]))

    def input_stats():
        return [(stat.st_ino, stat.st_size, stat.st_mtime_ns)
                for stat in (path.stat() for path in inputs)]

    before = input_stats()
    record = binding(spec)
    train, fit = record["train_end_t"], record["fit_end_t"]
    snapshots, link = load_validation_predictor(spec, device, record)
    rows, samples = validation_samples(snapshots, link, method, train, fit, BATCH_SIZES[method])
    candidates = []
    for coefficient in rows[0][0]:
        threshold, f1 = best_threshold([(scores[coefficient], truth) for scores, truth in rows])
        candidates.append({"lambda": coefficient, "threshold": threshold, "validation_f1": f1})
    best = max(candidates, key=lambda c: round(c["validation_f1"], 12))
    record.update(best, candidates=candidates, samples=samples)
    if before != input_stats():
        raise ValueError("calibration inputs changed during validation")
    _write_json(calibration_path(spec), record)
    return record
