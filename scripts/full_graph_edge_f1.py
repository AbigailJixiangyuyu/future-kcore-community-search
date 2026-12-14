"""Evaluate next-snapshot link prediction over the full observed graph."""

from bisect import bisect_right
from datetime import datetime, timezone
import hashlib
from itertools import combinations, islice
import json
import math
from pathlib import Path
import random
import time
import traceback

from scripts.evaluation_timeout import (
    EvaluationInterrupted, EvaluationTimedOut, evaluation_deadline,
)


PROTOCOL = "full_graph_edge_f1_v1"
SAMPLED_PROTOCOL = "full_graph_edge_f1_sampled_v1"


def snapshot_window(spec, *, start_t=None, max_samples=None):
    from datasets.baseline_eval import evaluation_start_t
    from datasets.dataset_builder import load_time_slice_manifest

    count = len(load_time_slice_manifest(spec["slices_dir"])["slices"])
    start_t = evaluation_start_t(count) if start_t is None else start_t
    if not 0 <= start_t < count - 1:
        raise ValueError("start_t must have a next snapshot")
    end_t = count - 2
    if max_samples is not None:
        end_t = min(end_t, start_t + max_samples - 1)
    return {"snapshot_count": count, "start_t": start_t, "end_t": end_t,
            "planned_snapshots": end_t - start_t + 1, "max_samples": max_samples}


def _pair_batches(node_count, batch_size):
    """Yield each unordered pair of positions once, without a dense matrix."""
    import numpy as np

    pairs = combinations(range(node_count), 2)
    while True:
        batch = list(islice(pairs, batch_size))
        if not batch:
            return
        yield np.asarray(batch, dtype=np.int64)


def _undirected_edges(edges):
    return {(min(u, v), max(u, v)) for u, v, *_ in edges if u != v}


def _evaluate_batches(nodes, truth, score_pairs, batches, *, threshold, strict,
                      thresholds=None, sampled=False):
    import numpy as np

    cutoffs = [threshold] if thresholds is None else thresholds
    predicted = dict.fromkeys(cutoffs, 0)
    overlap = dict.fromkeys(cutoffs, 0)
    scored = 0
    for pairs in batches:
        scores = np.asarray(score_pairs(pairs))
        if scores.shape != (len(pairs),) or not np.isfinite(scores).all():
            raise ValueError("link scorer must return one finite score per pair")
        scored += len(pairs)
        for cutoff in cutoffs:
            selected = pairs[scores > cutoff if strict else scores >= cutoff]
            predicted[cutoff] += len(selected)
            overlap[cutoff] += sum((u, v) in truth for u, v in nodes[selected].tolist())

    metric = "sampled_full_graph_edge_f1" if sampled else "full_graph_edge_f1"
    common = {"observed_nodes": len(nodes), "scored_pairs": scored, "truth_edges": len(truth)}
    by_threshold = {}
    for cutoff in cutoffs:
        tp = overlap[cutoff]
        denominator = predicted[cutoff] + len(truth)
        metrics = {"predicted_edges": predicted[cutoff], "true_positives": tp,
                   metric: 2.0 * tp / denominator if denominator else 1.0}
        if sampled:
            metrics.update(false_positives=predicted[cutoff] - tp,
                           false_negatives=len(truth) - tp)
        by_threshold[str(cutoff)] = metrics
    if thresholds is None:
        return {**common, **by_threshold[str(threshold)]}
    return {**common, "by_threshold": by_threshold}


def evaluate_snapshot(nodes, target_edges, score_pairs, *, batch_size, threshold, strict,
                      thresholds=None):
    """Accumulate exact edge-set counts from independent prediction batches."""
    return _evaluate_batches(nodes, _undirected_edges(target_edges), score_pairs,
                             _pair_batches(len(nodes), batch_size), threshold=threshold,
                             strict=strict, thresholds=thresholds)


def _sample_unlinked(nodes, occupied, size, rng):
    """Sample uniformly from the undirected complement without enumerating pairs."""
    if not size:
        return []
    n = len(nodes)
    position = {node: i for i, node in enumerate(nodes)}
    # Row i contains (i, i+1) through (i, n-1) in the upper triangle.
    row_start = [i * (2 * n - i - 1) // 2 for i in range(n)]
    blocked = sorted(row_start[position[u]] + position[v] - position[u] - 1
                     for u, v in occupied)
    # Subtract the earlier blocked positions to put each skip on the available-pair axis.
    skips = [rank - i for i, rank in enumerate(blocked)]
    sampled = []
    for rank in rng.sample(range(row_start[-1] - len(blocked)), size):
        pair_rank = rank + bisect_right(skips, rank)
        i = bisect_right(row_start, pair_rank) - 1
        j = i + 1 + pair_rank - row_start[i]
        sampled.append((nodes[i], nodes[j]))
    return sampled


def sample_pairs(nodes, target_edges, history, pairs_per_class, rng, *, allow_smaller=False):
    import numpy as np

    node_ids = nodes.tolist()
    known = set(node_ids)
    available_positives = {pair for pair in _undirected_edges(target_edges)
                           if pair[0] in known and pair[1] in known}
    total_pairs = len(nodes) * (len(nodes) - 1) // 2
    if allow_smaller:
        pairs_per_class = min(pairs_per_class, len(available_positives), total_pairs - len(available_positives))
        if not pairs_per_class:
            return None
    if min(len(available_positives), total_pairs - len(available_positives)) < pairs_per_class:
        raise ValueError("not enough observed-node pairs for {} samples per class".format(pairs_per_class))

    historical = history - available_positives
    occupied = history | available_positives
    available_unlinked = total_pairs - len(occupied)
    history_size = min(len(historical), max(pairs_per_class // 2, pairs_per_class - available_unlinked))
    positives = sorted(rng.sample(sorted(available_positives), pairs_per_class))
    historical_negatives = sorted(rng.sample(sorted(historical), history_size))
    unlinked_negatives = sorted(_sample_unlinked(
        node_ids, occupied, pairs_per_class - history_size, rng,
    ))
    cohort = json.dumps([positives, historical_negatives, unlinked_negatives], separators=(",", ":"))
    pairs = np.searchsorted(nodes, sorted(positives + historical_negatives + unlinked_negatives))
    return pairs, set(positives), {
        "sampled_historical_negatives": len(historical_negatives),
        "sampled_unlinked_negatives": len(unlinked_negatives),
        "sample_sha256": hashlib.sha256(cohort.encode("ascii")).hexdigest()}


def evaluate_sampled_snapshot(nodes, target_edges, history, score_pairs, *,
                              pairs_per_class, rng, batch_size, threshold, strict, thresholds=None):
    pairs, positives, metadata = sample_pairs(nodes, target_edges, history, pairs_per_class, rng)
    batches = (pairs[i:i + batch_size] for i in range(0, len(pairs), batch_size))
    metrics = _evaluate_batches(nodes, positives, score_pairs, batches, threshold=threshold,
                                strict=strict, thresholds=thresholds, sampled=True)
    return {**metrics, **metadata}


def empty_summary(spec, *, pairs_per_class=None, thresholds=None):
    overall = {"status": "no_samples", "samples": 0}
    report = {**spec, "completed_snapshots": 0, "per_snapshot": [], "overall": overall}
    if thresholds is None:
        metric = "sampled_full_graph_edge_f1" if pairs_per_class is not None else "full_graph_edge_f1"
        overall["mean_" + metric] = None
    else:
        report["thresholds"] = thresholds
        overall.update(by_threshold={}, best_thresholds=[])
    if pairs_per_class is not None:
        return {
            **report, "metrics_protocol": SAMPLED_PROTOCOL, "pairs_per_class": pairs_per_class,
            "pair_scope": "balanced_sample_from_unordered_pairs_of_nodes_observed_through_t",
            "truth_scope": "sampled_unique_undirected_edges_in_snapshot_t_plus_1",
        }
    return {
        **report, "metrics_protocol": PROTOCOL,
        "pair_scope": "all_unordered_pairs_of_nodes_observed_through_t",
        "truth_scope": "all_unique_undirected_edges_in_snapshot_t_plus_1",
    }


def run(spec, args, output, *, write_json):
    wall_start = time.perf_counter()
    summary_path = output / "summary.json"
    strict = spec["method"] in ("eagle", "zebra")
    pairs_per_class = args.pairs_per_class
    thresholds = args.thresholds
    metric = "sampled_full_graph_edge_f1" if pairs_per_class is not None else "full_graph_edge_f1"
    summary = empty_summary(spec, pairs_per_class=pairs_per_class, thresholds=thresholds)
    summary.update(status="running", created_at=datetime.now(timezone.utc).isoformat(),
                   threshold_comparison=">" if strict else ">=",
                   seed=args.seed, threads=args.threads, timeout_seconds=args.timeout_seconds,
                   timeout_scope="whole_evaluation_wall_time", truncated=False)
    if thresholds is None:
        summary["threshold"] = args.threshold
    records = summary["per_snapshot"]

    def persist():
        if records:
            overall = {"status": "complete", "samples": len(records)}
            mean_metric = "mean_" + metric
            if thresholds is None:
                overall[mean_metric] = math.fsum(row[metric] for row in records) / len(records)
            else:
                means = {str(t): math.fsum(row["by_threshold"][str(t)][metric] for row in records)
                         / len(records) for t in thresholds}
                highest = max(means.values())
                overall.update(by_threshold={t: {mean_metric: value} for t, value in means.items()},
                               best_thresholds=[t for t in thresholds if means[str(t)] == highest])
            summary.update(completed_snapshots=len(records), overall=overall)
        summary["wall_s"] = time.perf_counter() - wall_start
        write_json(summary_path, summary)

    persist()
    try:
        with evaluation_deadline(args.timeout_seconds, wall_start):
            if spec["checkpoint"] is None or not Path(spec["checkpoint"]).is_file():
                summary.update(status="missing_model", reason="no existing checkpoint found")
                return 0
            window = snapshot_window(spec, start_t=args.start_t, max_samples=args.max_samples)
            summary.update(window, phase="loading_model")
            persist()

            import numpy as np
            import torch
            from community.evaluation import BATCH_SIZES, load_link_predictor

            device = args.device
            if device == "auto":
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            if torch.device(device).type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            batch_size = args.batch_size or BATCH_SIZES[spec["method"]]
            summary.update(device=device, inference_batch_size=batch_size)
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.set_num_threads(args.threads)
            snapshots, predictor = load_link_predictor(spec, device=device)
            if len(snapshots) != window["snapshot_count"]:
                raise ValueError("snapshot count differs from slice manifest")

            start_t = window["start_t"]
            known = set()
            history = set()

            def observe_snapshot(t):
                known.update(snapshots[t]["core_dict"])
                if pairs_per_class is not None:
                    history.update(_undirected_edges(snapshots[t]["edge_list"]))

            if start_t:
                summary["phase"] = "initializing_history"
                persist()
                initialize = getattr(predictor, "initialize_time", predictor.prepare_time)
                initialize(start_t - 1)
                for t in range(start_t):
                    observe_snapshot(t)

            for t in range(start_t, window["end_t"] + 1):
                summary.update(active_t=t, phase="scoring_snapshot")
                persist()
                predictor.prepare_time(t)
                observe_snapshot(t)
                nodes = np.asarray(sorted(known), dtype=np.int64)

                def score_pairs(pairs):
                    return predictor.score_edges(nodes[pairs], target_t=t + 1,
                                                 batch_size=batch_size)

                if spec["method"] == "zebra" and len(nodes) >= 2:
                    score_pairs = predictor.pair_scorer(nodes, t)
                target_edges = snapshots[t + 1]["edge_list"]
                if pairs_per_class is None:
                    metrics = evaluate_snapshot(
                        nodes, target_edges, score_pairs,
                        batch_size=batch_size, threshold=args.threshold, strict=strict,
                        thresholds=thresholds,
                    )
                else:
                    # Use a method-independent generator for this snapshot's sample.
                    metrics = evaluate_sampled_snapshot(
                        nodes, target_edges, history, score_pairs, pairs_per_class=pairs_per_class,
                        rng=random.Random("{}:{}".format(args.seed, t)), batch_size=batch_size,
                        threshold=args.threshold, strict=strict, thresholds=thresholds,
                    )
                if time.perf_counter() - wall_start >= args.timeout_seconds:
                    raise EvaluationTimedOut()
                records.append({"t": t, "target_t": t + 1, **metrics})
                persist()
                if thresholds is None:
                    f1 = "{:.6f}".format(metrics[metric])
                else:
                    f1 = " ".join("{}:{:.6f}".format(cutoff, values[metric])
                                  for cutoff, values in metrics["by_threshold"].items())
                print("snapshots={}/{} t={} scored_pairs={} edge_f1={}".format(
                    len(records), window["planned_snapshots"], t, metrics["scored_pairs"], f1,
                ), flush=True)
            summary.update(status="complete", phase="finished")
            return 0
    except EvaluationTimedOut:
        summary.update(status="timed_out", truncated=True,
                       truncation_reason="evaluation_time_limit", timeout_enforced_by="worker")
        return 0
    except EvaluationInterrupted:
        summary.update(status="interrupted", reason="evaluation manually stopped")
        return 130
    except Exception as error:
        summary.update(status="failed", error="{}: {}".format(type(error).__name__, error))
        traceback.print_exc()
        return 1
    finally:
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        persist()
        print("status={} results={}".format(summary["status"], output), flush=True)
