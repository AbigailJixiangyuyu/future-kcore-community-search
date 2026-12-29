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
from scripts.cuda_startup import initialize_worker
from datasets.baseline_split import CURRENT_SPLIT
from methods.baseline_names import FORMAL
from methods.edge_generation import DEFAULT_EDGE_STRATEGY, EDGE_STRATEGIES
from scripts.evaluation_resources import EvaluationResources, SAMPLE_INTERVAL_S, empty_report
from scripts.evaluation_timeout import (
    EVALUATION_TIMEOUT_SECONDS, EvaluationInterrupted, EvaluationTimedOut, evaluation_deadline,
)
from scripts.training_metrics import training_time_metrics

METHODS = ("Ours",) + FORMAL
METRICS_PROTOCOL = "community_eval_v6_observed_topology_updates"


def resolve_spec(dataset, method, *, root=ROOT, checkpoint=None, allow_ours_variant=False):
    if dataset not in DATASETS:
        raise ValueError("unknown dataset: " + dataset)
    if method not in METHODS:
        raise ValueError("unknown method: " + method)
    source, configuration = DATASETS[dataset]
    slices = root / "data" / source / "time_slices" / configuration
    spec = {"dataset": dataset, "dataset_display_name": dataset,
            "method": method, "display_name": method, "slices_dir": str(slices.resolve()),
            "checkpoint": None}
    candidates = {}

    def add(path, **fields):
        path = Path(path).resolve()
        if path.is_file():
            candidates[path] = {**spec, "checkpoint": str(path), **fields}

    # The formal catalog includes completed runs delivered by either server.
    folder = root / "models" / dataset / method
    if method == "Ours":
        if (folder / "status.json").is_file():
            add(folder / "best.pt")
    else:
        record = folder / "training.json"
        if record.is_file():
            job = json.loads(record.read_text())
            if (job.get("dataset"), job.get("method"), job.get("status"), job.get("split_rule")) != (
                    dataset, method, "complete", CURRENT_SPLIT):
                raise ValueError("invalid catalog training record: " + str(record))
            fields = {"model_source": str(record.resolve())}
            if method == "EAGLE":
                fields["config"] = str((folder / "inference_config.json").resolve())
            add(folder / ("best.pth" if method == "EAGLE" else "best.pt"), **fields)

    if method == "Ours":
        for run in (root / "results").glob("ours_70_15_15_*"):
            add(run / (dataset + ".pt"))
        add(slices / "model_cache" / "hybrid_coreness.pt")
    else:
        for job_path in sorted((root / "results").glob(f"baseline_*/jobs/{method}__{dataset}.json")):
            job = json.loads(job_path.read_text())
            if job.get("split_rule") != CURRENT_SPLIT:
                continue
            if job.get("smoke") and checkpoint is None:
                continue
            if checkpoint is None and (job.get("status") != "complete"
                                       or job.get("source_status", "complete") != "complete"):
                continue
            if job.get("dataset") != dataset or job.get("method") != method:
                continue
            if Path(job["slices_dir"]).resolve() != slices.resolve():
                continue
            fields = {"model_source": str(job_path.resolve())}
            if method == "EAGLE":
                if not job.get("artifact"):
                    continue
                fields["config"] = str(Path(job["artifact"]) / "inference_config.json")
                if job.get("checkpoint"):
                    add(job["checkpoint"], **fields)
            else:
                if job.get("checkpoint"):
                    add(job["checkpoint"], **fields)
                # Partial checkpoints are only available by explicit request.
                add(job_path.parent.parent / "artifacts" / method / dataset / "best.pt", **fields)
                if job.get("artifact"):
                    add(Path(job["artifact"]) / "best.pt", **fields)
    if checkpoint is not None:
        path = Path(checkpoint).resolve()
        if method == "Ours" and allow_ours_variant:
            add(path)
        if path not in candidates:
            raise ValueError("checkpoint is not available for {} x {}: {}".format(dataset, method, path))
        return candidates[path]
    if not candidates:
        return spec
    newest = max(candidates, key=lambda path: (path.stat().st_mtime_ns, str(path)))
    return candidates[newest]


def _resolve_args_spec(args):
    checkpoint = getattr(args, "checkpoint", None)
    variant = args.method == "Ours" and getattr(args, "split", "test") == "validation"
    options = {"allow_ours_variant": True} if variant else {}
    spec = (resolve_spec(args.dataset, args.method, checkpoint=checkpoint, **options)
            if checkpoint is not None else resolve_spec(args.dataset, args.method))
    if args.method == "Ours":
        spec["edge_strategy"] = getattr(args, "edge_strategy", None) or DEFAULT_EDGE_STRATEGY
        spec["tcs_decay"] = "t_ppr_beta"
        for key in ("t_ppr_alpha", "t_ppr_beta"):
            if getattr(args, key, None) is not None:
                spec[key] = getattr(args, key)
    if args.method not in FORMAL:
        if args.threshold is None:
            args.threshold = .5
        return spec
    if not spec["checkpoint"] or args.describe:
        return spec
    from scripts.baseline_calibration import calibrate, read_calibration
    record = None
    if args.calibrate:
        import torch
        torch.set_num_threads(args.threads)
        device = args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu")
        record = calibrate(spec, device)
    automatic = args.threshold is None
    if automatic or args.method == "EAGLE":
        if record is None:
            record = read_calibration(spec)
        if automatic:
            args.threshold = record["threshold"]
        spec.update(calibrated_checkpoint_sha256=record["checkpoint_sha256"],
                    threshold_calibrated=automatic, validation_f1=record["validation_f1"])
        if args.method == "EAGLE":
            spec["lambda"] = record["lambda"]
    return spec


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(DATASETS))
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--edge-strategy", choices=EDGE_STRATEGIES,
                        help="Ours edge generator (default: legacy)")
    parser.add_argument("--device", default="auto", help="auto selects cuda:0 when available")
    parser.add_argument("--queued-gpu-uuid", help="GPU assigned by a queue that handles CUDA retries")
    parser.add_argument("--output-dir", type=Path, help="new/empty result directory")
    parser.add_argument("--checkpoint", type=Path,
                        help="pin an existing checkpoint for this dataset and method")
    parser.add_argument("--t-ppr-alpha", type=float,
                        help="override Ours walk termination probability at inference")
    parser.add_argument("--t-ppr-beta", type=float,
                        help="override shared TCS and T-PPR decay at inference")
    parser.add_argument("--split", choices=("validation", "test"), default="test",
                        help="validation is for Ours configuration selection")
    parser.add_argument("--start-t", type=int, help="start within the selected split's input window")
    parser.add_argument("--max-samples", type=int,
                        help="limit queries, or snapshots in a snapshot-only mode")
    cutoffs = parser.add_mutually_exclusive_group()
    cutoffs.add_argument("--threshold", type=float, help="explicit diagnostic cutoff instead of calibration")
    cutoffs.add_argument("--calibrate", action="store_true",
                         help="fit validation threshold before evaluating frozen test scores")
    parser.add_argument("--batch-size", type=int, help="override the method's inference batch size")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-sample-interval-s", type=float, default=SAMPLE_INTERVAL_S,
                        help="seconds between per-process GPU memory probes during community evaluation")
    parser.add_argument("--timeout-seconds", type=float, default=EVALUATION_TIMEOUT_SECONDS,
                        help="whole evaluation time limit; default 28800 (8 hours)")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--candidate-edge-f1-from", type=Path, metavar="BATCH_SUMMARY",
                       help="reproduce candidate edge F1 on a saved community query batch")
    scope.add_argument("--full-graph-edge-f1", action="store_true",
                       help="evaluate pairs from the full observed graph per next snapshot")
    scope.add_argument("--snapshot-updates-only", action="store_true",
                       help="time consecutive snapshot updates without executing queries")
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
    if any((output / name).exists() for name in ("summary.json", "queries.jsonl", "snapshot_updates.jsonl")):
        raise FileExistsError("refusing to overwrite existing evaluation: " + str(output))
    return output


def _cohort(spec, args):
    from community.evaluation import select_samples
    from datasets.baseline_eval import evaluation_window, query_set_sha256
    from datasets.dataset_builder import load_time_slice_manifest

    split = getattr(args, "split", "test")
    snapshots_only = getattr(args, "snapshot_updates_only", False)
    if snapshots_only:
        count = len(load_time_slice_manifest(spec["slices_dir"])["slices"])
        start, window_end = evaluation_window(count, split, args.start_t)
        samples = []
        end = min(window_end, start + args.max_samples - 1) if args.max_samples else window_end
    else:
        samples, start, count = select_samples(
            spec["slices_dir"], split=split, start_t=args.start_t, max_samples=args.max_samples,
        )
        _, window_end = evaluation_window(count, split)
        end = int(samples[-1]["t"]) if args.max_samples and samples else window_end
    window_start, _ = evaluation_window(count, split)
    return samples, {
        "split": split, "snapshot_count": count, "start_t": start,
        "split_input_start_t": window_start, "split_input_end_t": window_end,
        "split_target_start_t": window_start + 1, "split_target_end_t": window_end + 1,
        "snapshot_update_start_t": start, "snapshot_update_end_t": end,
        "planned_snapshot_updates": end - start + 1, "planned_queries": len(samples),
        "planned_query_set_sha256": query_set_sha256(samples),
        "query_time_count": len({int(s["t"]) for s in samples}),
        "sample_scope": ("snapshot_updates_only" if snapshots_only else
                         "shared_community_eval_non_empty_only"),
        "query_order": "t_then_k_then_q", "max_samples": args.max_samples,
    }


def _append_record(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def write_query_plan(output, samples):
    _write_json(output / "planned_queries.json", [
        {"q": int(s["query"]), "k": int(s["k"]), "t": int(s["t"])} for s in samples
    ])


def _read_records(path):
    if not path.exists():
        return []
    with path.open() as stream:
        # A hard kill can leave a truncated final line.
        return [json.loads(line) for line in stream if line.endswith("\n")]


def summarize_progress(summary, output):
    from community.evaluation import aggregate_records
    from community.snapshot_updates import aggregate_snapshot_updates
    from datasets.baseline_eval import query_set_sha256

    records = _read_records(output / "queries.jsonl")
    updates = _read_records(output / "snapshot_updates.jsonl")
    planned_queries = summary.get("planned_queries")
    planned_updates = summary.get("planned_snapshot_updates")
    summary.update(aggregate_records(records),
                   **aggregate_snapshot_updates(updates, planned_updates),
                   completed_queries=len(records),
                   query_coverage=len(records) / planned_queries if planned_queries else None,
                   snapshot_update_coverage=len(updates) / planned_updates if planned_updates else None,
                   query_set_sha256=query_set_sha256([dict(r, query=r["q"]) for r in records]))
    resource_path = output / "resource_peaks.json"
    report = (json.loads(resource_path.read_text()) if resource_path.is_file() else
              empty_report(interval_s=summary.get("gpu_memory", {}).get("sample_interval_s", SAMPLE_INTERVAL_S)))
    peaks = [phase["peak_gpu_memory_mib"] for phase in report["phases"].values()
             if phase["peak_gpu_memory_mib"] is not None]
    report.update(peak_gpu_memory_mib=max(peaks, default=None),
                  peak_scope="observed_until_timeout" if summary["status"] == "timed_out"
                  else "observed_during_evaluation")
    summary["gpu_memory"] = report


def run_evaluation(args, *, spec=None):
    output = _output_directory(args)
    summary_path = output / "summary.json"
    wall_start = time.perf_counter() - getattr(args, "startup_s", 0)
    from community.evaluation import BATCH_SIZES, TIMING_SCOPE
    from community.snapshot_updates import (
        SNAPSHOT_UPDATE_SCOPE, initialize_history, update_snapshot,
    )

    summary = {
        "dataset": args.dataset, "dataset_display_name": args.dataset,
        "method": args.method, "display_name": args.method, "status": "running",
        "split": getattr(args, "split", "test"),
        "metrics_protocol": METRICS_PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "timing_clock": "perf_counter", "timing_scope": TIMING_SCOPE,
        "timing_unit": "seconds", "average_scope": "all_executed_non_empty_truth_queries",
        "edge_metric_scope": "target_snapshot_edges_induced_by_true_community",
        "initialization_in_query_time": False, "metrics_in_query_time": False,
        "serialization_in_query_time": False, "query_preparation_in_query_time": True,
        "snapshot_updates_in_query_time": False,
        "snapshot_update_scope": SNAPSHOT_UPDATE_SCOPE,
        "snapshot_update_average_scope": "completed_snapshots_in_selected_window",
        "snapshot_updates_only": args.snapshot_updates_only,
        "snapshot_graph_rebuilt_during_update": False,
        "observed_core_recomputed": True,
        "observed_k_core_components_recomputed": args.method != "Ours",
        "derived_snapshot_features_recomputed": args.method == "Ours",
        "history_initialization_in_snapshot_update_time": False,
        "snapshot_file_io_in_update_time": False,
        "inference_batch_size": args.batch_size or BATCH_SIZES[args.method],
        "threads": args.threads, "seed": args.seed,
        "gpu_memory": empty_report(interval_s=args.gpu_sample_interval_s),
        "cross_query_prediction_cache": True,
        "timeout_seconds": args.timeout_seconds, "timeout_scope": "whole_evaluation_wall_time",
        "truncated": False,
    }
    if args.method == "Ours":
        summary["edge_strategy"] = ((spec or {}).get("edge_strategy")
                                    or getattr(args, "edge_strategy", None) or DEFAULT_EDGE_STRATEGY)
    completed_queries = completed_updates = 0
    resources = None

    def persist():
        summarize_progress(summary, output)
        summary["wall_s"] = time.perf_counter() - wall_start
        _write_json(summary_path, summary)

    _write_json(summary_path, summary)
    try:
        with evaluation_deadline(args.timeout_seconds, wall_start):
            import networkit as nk
            import numpy as np
            import torch
            from community.evaluation import build_predictor, iter_query_records, synchronize

            spec = _resolve_args_spec(args) if spec is None else spec
            if args.method == "Ours":
                spec = {"edge_strategy": summary["edge_strategy"], **spec}
            summary.update(spec)
            summary.update(training_time_metrics({**summary, **spec}))
            if spec["checkpoint"] is None:
                summary.update(status="missing_model", reason="no existing checkpoint found")
                print("No model: {} x {}".format(summary["dataset_display_name"],
                                                  summary["display_name"]), flush=True)
                return 0
            if args.method != "Ours":
                summary.update(threshold=args.threshold, threshold_calibrated=spec.get("threshold_calibrated", False))
            samples, cohort = _cohort(spec, args)
            summary.update(cohort)
            end_t = cohort["snapshot_update_end_t"]
            planned_updates = cohort["planned_snapshot_updates"]
            write_query_plan(output, samples)
            persist()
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
            nk.setNumberOfThreads(args.threads)
            summary["phase"] = "loading_model"
            persist()
            print("{} x {}: {} queries, checkpoint={}".format(
                summary["dataset_display_name"], summary["display_name"],
                len(samples), spec["checkpoint"]), flush=True)
            resources = EvaluationResources(output / "resource_peaks.json",
                                            cuda=summary["cuda_synchronized"], write_json=_write_json,
                                            interval_s=args.gpu_sample_interval_s)
            resources.set_phase("load_and_history")
            load_started = time.perf_counter()
            predictor = build_predictor(spec, device=device, threshold=args.threshold,
                                        batch_size=args.batch_size)
            if args.method == "Ours" and ("t_ppr_beta" in spec or "t_ppr_alpha" in spec):
                model = predictor.predictor
                summary.update(m=model.model.order - 1, k_s=model.t_ppr_index.top_l,
                               t_ppr_alpha=float(model.t_ppr.alpha), t_ppr_beta=float(model.t_ppr.beta),
                               tcs_beta=float(model.tcs_index.beta))
            synchronize(device)
            summary["load_s"] = time.perf_counter() - load_started
            summary["phase"] = "initializing_history"
            persist()
            summary["history_initialization_s"] = initialize_history(
                predictor, cohort["start_t"], method=args.method, device=device)
            summary["initialization_s"] = summary["load_s"] + summary["history_initialization_s"]
            resources.set_phase("updates_and_queries")
            samples_by_t = {}
            for sample in samples:
                samples_by_t.setdefault(int(sample["t"]), []).append(sample)
            for t in range(cohort["start_t"], end_t + 1):
                summary.update(phase="snapshot_update", active_t=t)
                persist()
                update = update_snapshot(predictor, t, method=args.method, device=device)
                if time.perf_counter() - wall_start >= args.timeout_seconds:
                    raise EvaluationTimedOut()
                _append_record(output / "snapshot_updates.jsonl", update)
                completed_updates += 1
                if not args.snapshot_updates_only:
                    summary["phase"] = "queries"
                persist()
                print("snapshot_updates={}/{} t={} last_update_s={:.6f}".format(
                    completed_updates, planned_updates, t, update["snapshot_update_s"]), flush=True)
                if args.snapshot_updates_only:
                    continue
                for record, _result in iter_query_records(
                        predictor, samples_by_t.get(t, ()), device=device):
                    if time.perf_counter() - wall_start >= args.timeout_seconds:
                        raise EvaluationTimedOut()
                    _append_record(output / "queries.jsonl", record)
                    completed_queries += 1
                    if completed_queries == 1 or completed_queries % 100 == 0 or completed_queries == len(samples):
                        persist()
                        print("queries={}/{} t={} last_query_s={:.6f}".format(
                            completed_queries, len(samples), record["t"], record["query_s"]), flush=True)
            summary["status"] = "complete" if samples or args.snapshot_updates_only else "no_samples"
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
        if resources is not None:
            resources.stop()
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        persist()
        if args.snapshot_updates_only:
            _write_json(output / "snapshot_updates.json", _read_records(output / "snapshot_updates.jsonl"))
        print("status={} results={}".format(summary["status"], output), flush=True)


def _startup_failure(args, reference, device, error):
    """Publish a terminal summary only after the startup retries are over."""
    output = _output_directory(args)
    timed_out = isinstance(error, TimeoutError)
    if reference is not None:
        from scripts import candidate_edge_f1
        summary = candidate_edge_f1.empty_summary(reference)
    else:
        summary = dict(dataset=args.dataset, method=args.method, seed=args.seed, split=args.split,
                       checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None)
        if args.full_graph_edge_f1:
            from scripts import full_graph_edge_f1
            summary = full_graph_edge_f1.empty_summary(summary, pairs_per_class=args.pairs_per_class)
        else:
            summary.update(metrics_protocol=METRICS_PROTOCOL, snapshot_updates_only=args.snapshot_updates_only)
            if args.method == "Ours":
                summary["edge_strategy"] = args.edge_strategy or DEFAULT_EDGE_STRATEGY
    summary.update(status="timed_out" if timed_out else "failed", phase="cuda_initialization",
                   device=device, timeout_seconds=args.timeout_seconds, truncated=timed_out,
                   finished_at=datetime.now(timezone.utc).isoformat())
    if timed_out:
        summary.update(truncation_reason="evaluation_time_limit", timeout_enforced_by="worker")
    else:
        summary.update(error=f"{type(error).__name__}: {error}")
    if reference is None and not args.full_graph_edge_f1:
        summarize_progress(summary, output)
    _write_json(output / "summary.json", summary)
    print("status={} results={}".format(summary["status"], output), flush=True)
    return 0 if timed_out else 1


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.edge_strategy is not None and args.method != "Ours":
        parser.error("--edge-strategy is only available for Ours")
    if args.queued_gpu_uuid is not None and (not args.queued_gpu_uuid or args.device != "cuda:0"):
        parser.error("queued workers require a GPU UUID and --device cuda:0")
    if args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("threads and batch size must be positive")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("max-samples must be positive")
    if args.split == "validation" and args.method != "Ours":
        parser.error("validation split is for Ours; fitted/calibrated baselines are evaluated on test")
    for value in (args.t_ppr_alpha, args.t_ppr_beta):
        if value is not None and (args.method != "Ours" or not 0 < value < 1):
            parser.error("T-PPR overrides require Ours and values strictly between 0 and 1")
    if args.calibrate and (args.method not in FORMAL or args.candidate_edge_f1_from
                           or args.snapshot_updates_only):
        parser.error("calibration requires a formal baseline and a prediction evaluation")
    def valid(value):
        return math.isfinite(value) and value >= 0 and (args.method == "EAGLE" or value <= 1)
    if args.threshold is not None and not valid(args.threshold):
        parser.error("invalid threshold for this model")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("timeout-seconds must be positive and finite")
    if not math.isfinite(args.gpu_sample_interval_s) or args.gpu_sample_interval_s <= 0:
        parser.error("gpu-sample-interval-s must be positive and finite")
    if args.full_graph_edge_f1 and args.method == "Ours":
        parser.error("full-graph-edge-f1 supports link prediction baselines only")
    if args.pairs_per_class is not None and (not args.full_graph_edge_f1 or args.pairs_per_class < 1):
        parser.error("pairs-per-class must be positive and requires --full-graph-edge-f1")
    reference = None
    if args.candidate_edge_f1_from:
        from scripts import candidate_edge_f1
        if args.method == "Ours":
            parser.error("candidate-edge-f1-from supports link prediction baselines only")
        if args.checkpoint is not None:
            parser.error("candidate-edge-f1-from already pins the reference checkpoint")
        try:
            jobs = candidate_edge_f1.load_reference_jobs(args.candidate_edge_f1_from)
            reference = jobs[(args.dataset, args.method)]
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
    threads = reference.get("threads", args.threads) if reference else args.threads
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = str(threads)
    if not args.describe and (reference is None or reference["status"] == "queued"):
        device = reference["device"] if reference and args.device == "auto" else args.device
        try:
            queued = args.queued_gpu_uuid is not None
            args.startup_s = initialize_worker(
                device, timeout_seconds=args.timeout_seconds, queued=queued,
                restart=not queued and __name__ == "__main__",
            ) or 0
            if queued:
                import torch
                actual = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
                if torch.cuda.device_count() != 1 or actual != args.queued_gpu_uuid.removeprefix("GPU-"):
                    raise RuntimeError(f"CUDA device mismatch: expected {args.queued_gpu_uuid}, got {actual}")
        except (RuntimeError, UserWarning, TimeoutError, AssertionError) as error:
            traceback.print_exc()
            return _startup_failure(args, reference, device, error)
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
                                     timeout_seconds=args.timeout_seconds, write_json=_write_json,
                                     startup_s=getattr(args, "startup_s", 0))
    if args.full_graph_edge_f1:
        from scripts import full_graph_edge_f1

        try:
            spec = _resolve_args_spec(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.describe:
            report = full_graph_edge_f1.empty_summary(spec, pairs_per_class=args.pairs_per_class)
            try:
                report.update(full_graph_edge_f1.snapshot_window(
                    spec, start_t=args.start_t, max_samples=args.max_samples,
                ))
            except (OSError, ValueError, KeyError) as error:
                parser.error(str(error))
            report["status"] = "ready" if spec["checkpoint"] else "missing_model"
            report["threshold"] = args.threshold
            print(json.dumps(report, indent=2))
            return 0
        return full_graph_edge_f1.run(spec, args, _output_directory(args), write_json=_write_json)
    if args.describe:
        try:
            spec = _resolve_args_spec(args)
            _samples, cohort = _cohort(spec, args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps({**spec, **cohort,
                          "status": "ready" if spec["checkpoint"] else "missing_model"}, indent=2))
        return 0
    return run_evaluation(args)


if __name__ == "__main__":
    sys.exit(main())
