#!/usr/bin/env python3
"""Evaluate a dataset/method using existing checkpoints and shared community queries."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the prepared dataset locations, not inferred or rebuilt time windows.
from scripts.baseline_training_batch import DATASETS, FORMAL_DATASETS
from methods.baseline_names import AVAILABLE, FORMAL
from scripts.evaluation_timeout import (
    EVALUATION_TIMEOUT_SECONDS, EvaluationInterrupted, EvaluationTimedOut, evaluation_deadline,
)
from scripts.training_metrics import training_time_metrics

METHODS = ("ours",) + FORMAL
ALL_METHODS = ("ours",) + AVAILABLE
METRICS_PROTOCOL = "community_eval_v2_separate_snapshot_updates"


def resolve_spec(dataset, method, *, root=ROOT, checkpoint=None):
    source, configuration = DATASETS[dataset]
    slices = root / "data" / source / "time_slices" / configuration
    spec = {"dataset": dataset, "method": method, "slices_dir": str(slices.resolve()),
            "checkpoint": None}
    candidates = {}

    def add(path, **fields):
        path = Path(path).resolve()
        if path.is_file():
            candidates[path] = {**spec, "checkpoint": str(path), **fields}

    if method == "ours":
        for pattern in ("ours_*", "float32_training_*"):
            for run in (root / "results").glob(pattern):
                add(run / (dataset + ".pt"))
        add(slices / "model_cache" / "hybrid_coreness.pt")
    else:
        for job_path in sorted((root / "results").glob("baseline_*/jobs/*.json")):
            job = json.loads(job_path.read_text())
            if job.get("smoke") and checkpoint is None:
                continue
            if job.get("dataset") != dataset or job.get("method") != method:
                continue
            if Path(job["slices_dir"]).resolve() != slices.resolve():
                continue
            fields = {"model_source": str(job_path.resolve())}
            if method in ("eagle", "eagle_hybrid"):
                if not job.get("artifact"):
                    continue
                fields["config"] = str(Path(job["artifact"]) / "inference_config.json")
                if job.get("checkpoint"):
                    add(job["checkpoint"], **fields)
            elif method == "zebra":
                name = job.get("zebra_dataset")
                if not name:
                    continue
                fields["zebra_dataset"] = name
                if job.get("checkpoint"):
                    add(job["checkpoint"], **fields)
                for path in (root / "third_party/Zebra/saved_checkpoints").glob(name + "-*.pth"):
                    add(path, **fields)
            else:
                if job.get("checkpoint"):
                    add(job["checkpoint"], **fields)
                # Failed/timed-out jobs may still have a usable best checkpoint.
                add(job_path.parent.parent / "artifacts" / method / dataset / "best.pt", **fields)
                if job.get("artifact"):
                    add(Path(job["artifact"]) / "best.pt", **fields)
    if checkpoint is not None:
        path = Path(checkpoint).resolve()
        if path not in candidates:
            raise ValueError("checkpoint is not available for {} x {}: {}".format(dataset, method, path))
        return candidates[path]
    if not candidates:
        return spec
    newest = max(candidates, key=lambda path: (path.stat().st_mtime_ns, str(path)))
    return candidates[newest]


def _resolve_args_spec(args):
    checkpoint = getattr(args, "checkpoint", None)
    spec = (resolve_spec(args.dataset, args.method, checkpoint=checkpoint)
            if checkpoint is not None else resolve_spec(args.dataset, args.method))
    if args.method not in FORMAL:
        if args.threshold is None:
            args.threshold = .5
        return spec
    if not spec["checkpoint"] or args.describe:
        return spec
    from scripts.baseline_calibration import calibrate, calibration_path, file_hash, read_calibration
    if args.calibrate:
        import torch
        torch.set_num_threads(args.threads)
        device = args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu")
        calibrate(spec, device)
    automatic = args.threshold is None and args.thresholds is None
    if automatic or args.method == "eagle_hybrid":
        record = read_calibration(spec)
        if automatic:
            args.threshold = record["threshold"]
        spec.update(calibration_sha256=file_hash(calibration_path(spec)),
                    threshold_calibrated=automatic, validation_f1=record["validation_f1"],
                    validation_sample_sha256=record["sample_sha256"])
        if args.method == "eagle_hybrid":
            spec["lambda"] = record["lambda"]
    return spec


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(DATASETS))
    parser.add_argument("method", type=str.lower, choices=ALL_METHODS)
    parser.add_argument("--device", default="auto", help="auto selects cuda:0 when available")
    parser.add_argument("--output-dir", type=Path, help="new/empty result directory")
    parser.add_argument("--checkpoint", type=Path,
                        help="pin an existing checkpoint for this dataset and method")
    parser.add_argument("--start-t", type=int, help="default: floor(0.85 * snapshot_count)")
    parser.add_argument("--max-samples", type=int,
                        help="limit queries, or snapshots with --full-graph-edge-f1")
    cutoffs = parser.add_mutually_exclusive_group()
    cutoffs.add_argument("--threshold", type=float, help="explicit diagnostic cutoff instead of calibration")
    cutoffs.add_argument("--calibrate", action="store_true",
                         help="fit validation threshold before evaluating frozen test scores")
    cutoffs.add_argument("--thresholds", nargs="+", type=float,
                         help="with --full-graph-edge-f1, evaluate all cutoffs from one set of scores")
    parser.add_argument("--batch-size", type=int, help="override the method's inference batch size")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-seconds", type=float, default=EVALUATION_TIMEOUT_SECONDS,
                        help="whole evaluation time limit; default 21600 (6 hours)")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--candidate-edge-f1-from", type=Path, metavar="BATCH_SUMMARY",
                       help="reproduce candidate edge F1 on a saved community query batch")
    scope.add_argument("--full-graph-edge-f1", action="store_true",
                       help="evaluate pairs from the full observed graph per next snapshot")
    parser.add_argument("--pairs-per-class", type=int,
                        help="with --full-graph-edge-f1, sample this many positives and negatives each")
    parser.add_argument("--describe", action="store_true",
                        help="show resolved checkpoint and query cohort without executing queries")
    return parser


def _write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _output_directory(args):
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
    else:
        parent = ROOT / "outputs/community_evaluations" / args.dataset / args.method
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S") + "_",
                                       dir=parent))
    if (output / "summary.json").exists():
        raise FileExistsError("refusing to overwrite existing evaluation: " + str(output / "summary.json"))
    return output


def _cohort(spec, args):
    from community.evaluation import select_samples
    from datasets.baseline_eval import query_set_sha256
    samples, start_t, count = select_samples(
        spec["slices_dir"], start_t=args.start_t, max_samples=args.max_samples,
    )
    return samples, {
        "snapshot_count": count, "start_t": start_t, "planned_queries": len(samples),
        "query_set_sha256": query_set_sha256(samples),
        "query_time_count": len({int(s["t"]) for s in samples}),
        "sample_scope": "shared_community_eval_non_empty_only",
        "query_order": "t_then_k_then_q", "max_samples": args.max_samples,
    }


def run_evaluation(args, *, spec=None):
    output = _output_directory(args)
    summary_path = output / "summary.json"
    wall_start = time.perf_counter()
    from community.evaluation import BATCH_SIZES, TIMING_SCOPE, aggregate_records
    from community.snapshot_updates import (
        SNAPSHOT_UPDATE_SCOPE, aggregate_snapshot_updates, initialize_history, update_snapshot,
    )
    from datasets.baseline_eval import query_set_sha256

    summary = {
        "dataset": args.dataset, "method": args.method, "status": "running",
        "metrics_protocol": METRICS_PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "timing_clock": "perf_counter", "timing_scope": TIMING_SCOPE,
        "timing_unit": "seconds", "average_scope": "all_executed_non_empty_truth_queries",
        "edge_metric_scope": "target_snapshot_edges_induced_by_true_community",
        "initialization_in_query_time": False, "metrics_in_query_time": False,
        "serialization_in_query_time": False, "query_preparation_in_query_time": True,
        "snapshot_updates_in_query_time": False,
        "snapshot_update_scope": SNAPSHOT_UPDATE_SCOPE,
        "snapshot_update_average_scope": "completed_snapshots_in_contiguous_test_window",
        "derived_snapshot_features_recomputed": True,
        "history_initialization_in_snapshot_update_time": False,
        "snapshot_file_io_in_update_time": False,
        "inference_batch_size": args.batch_size or BATCH_SIZES[args.method],
        "threads": args.threads, "seed": args.seed,
        "cross_query_prediction_cache": args.method == "ours",
        "timeout_seconds": args.timeout_seconds, "timeout_scope": "whole_evaluation_wall_time",
        "truncated": False,
    }
    records = []
    snapshot_records = []
    planned_updates = 0
    samples = []

    def persist():
        summary.update(aggregate_records(records),
                       **aggregate_snapshot_updates(snapshot_records, planned_updates),
                       completed_queries=len(records),
                       query_set_sha256=query_set_sha256(samples[:len(records)]),
                       wall_s=time.perf_counter() - wall_start)
        _write_json(summary_path, summary)

    persist()
    try:
        with evaluation_deadline(args.timeout_seconds, wall_start):
            import numpy as np
            import torch
            from community.evaluation import build_predictor, iter_query_records, synchronize

            spec = _resolve_args_spec(args) if spec is None else spec
            summary.update(spec)
            summary.update(training_time_metrics({**summary, **spec}))
            if spec["checkpoint"] is None:
                summary.update(status="missing_model", reason="no existing checkpoint found")
                print("No model: {} x {}".format(args.dataset, args.method), flush=True)
                return 0
            if args.method != "ours":
                summary.update(threshold=args.threshold, threshold_calibrated=spec.get("threshold_calibrated", False))
            samples, cohort = _cohort(spec, args)
            summary.update(cohort, planned_query_set_sha256=query_set_sha256(samples))
            end_t = (max(int(sample["t"]) for sample in samples)
                     if args.max_samples and samples else cohort["snapshot_count"] - 2)
            planned_updates = end_t - cohort["start_t"] + 1
            summary.update(snapshot_update_start_t=cohort["start_t"], snapshot_update_end_t=end_t)
            summary["query_set_sha256"] = query_set_sha256([])
            device = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device
            if device == "auto":
                device = "cpu"
            if torch.device(device).type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            summary["device"] = device
            summary["cuda_synchronized"] = torch.device(device).type == "cuda"
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.set_num_threads(args.threads)
            summary["phase"] = "loading_model"
            persist()
            print("{} x {}: {} queries, checkpoint={}".format(
                args.dataset, args.method, len(samples), spec["checkpoint"]), flush=True)
            load_started = time.perf_counter()
            predictor = build_predictor(spec, device=device, threshold=args.threshold,
                                        batch_size=args.batch_size)
            synchronize(device)
            summary["load_s"] = time.perf_counter() - load_started
            summary["phase"] = "initializing_history"
            persist()
            summary["history_initialization_s"] = initialize_history(
                predictor, cohort["start_t"], device=device)
            summary["initialization_s"] = summary["load_s"] + summary["history_initialization_s"]
            samples_by_t = {}
            for sample in samples:
                samples_by_t.setdefault(int(sample["t"]), []).append(sample)
            for t in range(cohort["start_t"], end_t + 1):
                summary.update(phase="snapshot_update", active_t=t)
                persist()
                update = update_snapshot(predictor, t, method=args.method, device=device)
                if time.perf_counter() - wall_start >= args.timeout_seconds:
                    raise EvaluationTimedOut()
                snapshot_records.append(update)
                summary["phase"] = "queries"
                persist()
                print("snapshot_updates={}/{} t={} last_update_s={:.6f}".format(
                    len(snapshot_records), planned_updates, t, update["snapshot_update_s"]), flush=True)
                for record, _result in iter_query_records(
                        predictor, samples_by_t.get(t, ()), device=device):
                    if time.perf_counter() - wall_start >= args.timeout_seconds:
                        raise EvaluationTimedOut()
                    records.append(record)
                    # Persist completed work even when the next update/query times out.
                    persist()
                    if len(records) == 1 or len(records) % 100 == 0 or len(records) == len(samples):
                        print("queries={}/{} t={} last_query_s={:.6f}".format(
                            len(records), len(samples), record["t"], record["query_s"]), flush=True)
            summary["status"] = "complete" if samples else "no_samples"
            summary["phase"] = "finished"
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


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("threads and batch size must be positive")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("max-samples must be positive")
    if args.calibrate and (args.method not in FORMAL or args.candidate_edge_f1_from):
        parser.error("calibration requires a formal baseline with no reference batch")
    def valid(value):
        return math.isfinite(value) and value >= 0 and (args.method == "eagle_hybrid" or value <= 1)
    if args.threshold is not None and not valid(args.threshold):
        parser.error("invalid threshold for this model")
    if args.thresholds is not None:
        if not args.full_graph_edge_f1:
            parser.error("thresholds requires --full-graph-edge-f1")
        if len(set(args.thresholds)) != len(args.thresholds) or not all(map(valid, args.thresholds)):
            parser.error("thresholds must be unique and valid for this model")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("timeout-seconds must be positive and finite")
    if args.full_graph_edge_f1 and args.method == "ours":
        parser.error("full-graph-edge-f1 supports link prediction baselines only")
    if args.pairs_per_class is not None and (not args.full_graph_edge_f1 or args.pairs_per_class < 1):
        parser.error("pairs-per-class must be positive and requires --full-graph-edge-f1")
    reference = None
    if args.candidate_edge_f1_from:
        from scripts import candidate_edge_f1
        if args.method == "ours":
            parser.error("candidate-edge-f1-from supports link prediction baselines only")
        if args.checkpoint is not None:
            parser.error("candidate-edge-f1-from already pins the reference checkpoint")
        try:
            jobs = candidate_edge_f1.load_reference_jobs(args.candidate_edge_f1_from)
            reference = jobs[(args.dataset, args.method)]
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
    if (args.method == "swift" and not args.describe
            and (reference is None or reference["status"] == "queued")
            and os.environ.get("CORENESS_SWIFT_EVAL") != "1"):
        env = dict(os.environ, CORENESS_SWIFT_EVAL="1")
        command = ["bash", str(ROOT / "third_party/SWIFT/run_local.sh"), str(Path(__file__).resolve())]
        os.execvpe("bash", command + (list(argv) if argv is not None else sys.argv[1:]), env)
    threads = reference.get("threads", args.threads) if reference else args.threads
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = str(threads)
    if reference is not None:
        if args.describe:
            report = candidate_edge_f1.empty_summary(reference)
            if reference["status"] == "queued":
                try:
                    candidate_edge_f1.select_reference_queries(reference)
                except (OSError, ValueError, KeyError) as error:
                    parser.error(str(error))
                report["status"] = "ready"
            print(json.dumps(report, indent=2))
            return 0
        return candidate_edge_f1.run(reference, _output_directory(args), device=args.device,
                                     timeout_seconds=args.timeout_seconds, write_json=_write_json)
    if args.full_graph_edge_f1:
        from scripts import full_graph_edge_f1

        try:
            spec = _resolve_args_spec(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.describe:
            report = full_graph_edge_f1.empty_summary(spec, pairs_per_class=args.pairs_per_class,
                                                      thresholds=args.thresholds)
            try:
                report.update(full_graph_edge_f1.snapshot_window(
                    spec, start_t=args.start_t, max_samples=args.max_samples,
                ))
            except (OSError, ValueError, KeyError) as error:
                parser.error(str(error))
            report["status"] = "ready" if spec["checkpoint"] else "missing_model"
            if args.thresholds is None:
                report["threshold"] = args.threshold
            print(json.dumps(report, indent=2))
            return 0
        return full_graph_edge_f1.run(spec, args, _output_directory(args), write_json=_write_json)
    if args.describe:
        try:
            spec = _resolve_args_spec(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        _samples, cohort = _cohort(spec, args)
        print(json.dumps({**spec, **cohort,
                          "status": "ready" if spec["checkpoint"] else "missing_model"}, indent=2))
        return 0
    return run_evaluation(args)


if __name__ == "__main__":
    sys.exit(main())
