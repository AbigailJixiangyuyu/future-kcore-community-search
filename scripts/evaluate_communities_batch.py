#!/usr/bin/env python3
"""Evaluate all available dataset/method checkpoints one subprocess at a time."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import candidate_edge_f1, evaluate_communities as evaluator
from scripts import full_graph_edge_f1
from scripts.evaluation_timeout import EVALUATION_TIMEOUT_SECONDS, wait_for_evaluation

TERMINAL_RESULTS = ("complete", "no_samples", "timed_out")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(evaluator.DATASETS),
                        default=list(evaluator.FORMAL_DATASETS))
    parser.add_argument("--methods", nargs="+", type=str.lower,
                        choices=evaluator.ALL_METHODS)
    parser.add_argument("--output-dir", type=Path, help="new/empty batch result directory")
    parser.add_argument("--dry-run", action="store_true",
                        help="print checkpoint plan without running queries or creating output")
    parser.add_argument("--resume-from", type=Path,
                        help="previous batch directory; reuse terminal results, restart unfinished jobs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    cutoffs = parser.add_mutually_exclusive_group()
    cutoffs.add_argument("--threshold", type=float)
    cutoffs.add_argument("--thresholds", nargs="+", type=float,
                         help="with --full-graph-edge-f1, evaluate all cutoffs from one set of scores")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--start-t", type=int)
    parser.add_argument("--max-samples", type=int,
                        help="limit queries, or snapshots with --full-graph-edge-f1")
    parser.add_argument("--timeout-seconds", type=float, default=EVALUATION_TIMEOUT_SECONDS,
                        help="per evaluation wall limit; default 21600 (6 hours)")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--candidate-edge-f1-from", type=Path, metavar="BATCH_SUMMARY",
                       help="reproduce candidate edge F1 on a saved community query batch")
    scope.add_argument("--full-graph-edge-f1", action="store_true",
                       help="evaluate pairs from the full observed graph per next snapshot")
    parser.add_argument("--pairs-per-class", type=int,
                        help="with --full-graph-edge-f1, sample this many positives and negatives each")
    return parser


def selected_methods(args):
    if args.methods is not None:
        return args.methods
    link_only = args.candidate_edge_f1_from or args.full_graph_edge_f1
    return [method for method in evaluator.METHODS
            if not link_only or method != "ours"]


def metrics_protocol(args):
    if args.full_graph_edge_f1:
        return (full_graph_edge_f1.SAMPLED_PROTOCOL if args.pairs_per_class is not None
                else full_graph_edge_f1.PROTOCOL)
    return candidate_edge_f1.PROTOCOL if args.candidate_edge_f1_from else evaluator.METRICS_PROTOCOL


def _matching_calibration(args, result):
    if (args.candidate_edge_f1_from or result["method"] not in evaluator.FORMAL
            or args.threshold is not None or args.thresholds is not None):
        return True
    from scripts.baseline_calibration import calibration_path, file_hash, read_calibration
    spec = evaluator.resolve_spec(result["dataset"], result["method"])
    if not spec["checkpoint"] or spec["checkpoint"] != result.get("checkpoint"):
        return False
    try:
        record = read_calibration(spec)
        return (result.get("threshold_calibrated") and record["threshold"] == result.get("threshold")
                and result.get("calibration_sha256") == file_hash(calibration_path(spec)))
    except (OSError, ValueError, KeyError):
        return False


def plan_jobs(args):
    reference_path = args.candidate_edge_f1_from
    reference_jobs = candidate_edge_f1.load_reference_jobs(reference_path) if reference_path else None
    protocol = metrics_protocol(args)
    previous = {}
    if args.resume_from:
        source = args.resume_from.resolve() / "summary.json"
        state = json.loads(source.read_text())
        source_path = str(reference_path.resolve()) if reference_path else None
        if state["evaluation_options"].get("candidate_edge_f1_from") != source_path:
            raise ValueError("resume must preserve the candidate edge F1 reference batch")
        if not reference_path:
            for name in ("start_t", "max_samples", "seed", "pairs_per_class", "thresholds"):
                if state["evaluation_options"].get(name) != getattr(args, name):
                    raise ValueError("resume must preserve evaluation option: " + name)
            if args.thresholds is None and state["evaluation_options"].get("threshold") != args.threshold:
                raise ValueError("resume must preserve evaluation option: threshold")
        previous = {(job["dataset"], job["method"]): job for job in state["jobs"]}
    jobs = []
    for dataset in args.datasets:
        for method in selected_methods(args):
            key = (dataset, method)
            reference = None
            if reference_jobs is not None:
                reference = reference_jobs.get(key, {
                    "dataset": dataset, "method": method, "checkpoint": None,
                    "status": "skipped_no_community_score", "reason": "absent from the reference batch",
                })
            old = previous.get(key)
            if old and old["status"] in TERMINAL_RESULTS:
                result = json.loads(Path(old["summary"]).read_text())
                if (result.get("status") != old["status"] or result.get("dataset") != dataset
                        or result.get("method") != method):
                    raise ValueError("inconsistent previous evaluation summary: " + old["summary"])
                same_reference = reference is None or (
                    result.get("checkpoint") == reference["checkpoint"]
                    and result.get("community_reference") == reference.get("community_reference")
                )
                if (result.get("metrics_protocol") == protocol and same_reference
                        and _matching_calibration(args, result)):
                    jobs.append({**old, "result": result, "reused": True, "reused_from": str(source)})
                    continue
            if reference is not None:
                jobs.append(dict(reference))
                continue
            spec = evaluator.resolve_spec(dataset, method)
            job = {**spec, "status": "queued" if spec["checkpoint"] else "skipped_missing_model"}
            if args.full_graph_edge_f1:
                job["metrics_protocol"] = protocol
            if args.pairs_per_class is not None:
                job["pairs_per_class"] = args.pairs_per_class
            if args.thresholds is not None:
                job["thresholds"] = args.thresholds
            if not spec["checkpoint"]:
                job["reason"] = "no existing checkpoint found"
            jobs.append(job)
    return jobs


def _state(args, jobs):
    options = {name: getattr(args, name) for name in (
        "device", "threads", "seed", "batch_size", "start_t", "max_samples",
        "timeout_seconds",
    )}
    if args.thresholds is None:
        options["threshold"] = args.threshold
    else:
        options["thresholds"] = args.thresholds
    if args.candidate_edge_f1_from:
        options = {
            "candidate_edge_f1_from": str(args.candidate_edge_f1_from.resolve()),
            "device": args.device, "timeout_seconds": args.timeout_seconds,
        }
    if args.full_graph_edge_f1:
        options["full_graph_edge_f1"] = True
    if args.pairs_per_class is not None:
        options["pairs_per_class"] = args.pairs_per_class
    return {
        "status": "planned", "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics_protocol": metrics_protocol(args),
        "datasets": args.datasets, "methods": selected_methods(args),
        "total_combinations": len(jobs),
        "planned_evaluations": sum(job["status"] == "queued" for job in jobs),
        "reused_evaluations": sum(bool(job.get("reused")) for job in jobs),
        "skipped_missing_models": sum(job["status"] == "skipped_missing_model" for job in jobs),
        "resume_from": str(args.resume_from.resolve()) if args.resume_from else None,
        "evaluation_options": options,
        "counts": dict(Counter(job["status"] for job in jobs)), "jobs": jobs,
    }


def _output_directory(args):
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError("refusing to overwrite non-empty batch directory: " + str(output))
        return output
    parent = ROOT / "outputs/community_evaluations/batches"
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S") + "_",
                                dir=parent)).resolve()


def _save(output, state):
    state["counts"] = dict(Counter(job["status"] for job in state["jobs"]))
    evaluator._write_json(output / "summary.json", state)


def evaluation_command(args, job, output):
    command = [sys.executable, "-u", str(ROOT / "scripts/evaluate_communities.py"),
               job["dataset"], job["method"], "--output-dir", str(output)]
    if args.candidate_edge_f1_from:
        command.extend(["--candidate-edge-f1-from", str(args.candidate_edge_f1_from.resolve())])
        names = ("device", "timeout_seconds")
    else:
        if job.get("checkpoint"):
            command.extend(["--checkpoint", job["checkpoint"]])
        if args.full_graph_edge_f1:
            command.append("--full-graph-edge-f1")
        names = ("device", "threads", "seed", "batch_size", "start_t", "max_samples",
                 "timeout_seconds", "pairs_per_class")
        if args.thresholds is None:
            names += ("threshold",)
        else:
            command.extend(["--thresholds", *map(str, args.thresholds)])
    for name in names:
        value = getattr(args, name)
        if value is not None:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    return command


def _run_evaluation(command, *, timeout_seconds, **kwargs):
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    return wait_for_evaluation(process, timeout_seconds)


def _result(job, summary_path, *, exceeded, timeout_seconds, wall_s):
    full_graph = job.get("metrics_protocol") in (full_graph_edge_f1.PROTOCOL,
                                                  full_graph_edge_f1.SAMPLED_PROTOCOL)
    if summary_path.is_file():
        result = json.loads(summary_path.read_text())
        if result.get("dataset") != job["dataset"] or result.get("method") != job["method"]:
            raise ValueError("evaluation summary dataset/method mismatch")
        if job.get("community_reference") and (
            result.get("metrics_protocol") != candidate_edge_f1.PROTOCOL
            or result.get("community_reference") != job["community_reference"]
            or result.get("checkpoint") != job["checkpoint"]
            or (result.get("status") == "complete" and result.get("pairing_status") != "aligned")
        ):
            raise ValueError("candidate edge F1 summary does not match the reference evaluation")
        if full_graph and (
            result.get("metrics_protocol") != job["metrics_protocol"]
            or result.get("checkpoint") != job["checkpoint"]
            or result.get("pairs_per_class") != job.get("pairs_per_class")
            or result.get("thresholds") != job.get("thresholds")
        ):
            raise ValueError("full graph edge F1 summary does not match the planned evaluation")
    elif exceeded and job.get("community_reference"):
        result = candidate_edge_f1.empty_summary(job)
    elif exceeded and full_graph:
        result = full_graph_edge_f1.empty_summary(job, pairs_per_class=job.get("pairs_per_class"),
                                                  thresholds=job.get("thresholds"))
    elif exceeded:
        result = {"dataset": job["dataset"], "method": job["method"],
                  "metrics_protocol": evaluator.METRICS_PROTOCOL,
                  "completed_queries": 0, "checkpoint": job["checkpoint"],
                  "completed_snapshot_updates": 0, "total_snapshot_update_s": 0.0,
                  "snapshot_updates_status": "no_samples",
                  "overall": {"status": "no_samples", "samples": 0},
                  "per_k": {str(k): {"status": "no_samples", "samples": 0} for k in range(3, 8)}}
        result.update(evaluator.training_time_metrics(job))
    else:
        raise FileNotFoundError("evaluator did not write summary: " + str(summary_path))
    if exceeded and result.get("status") not in TERMINAL_RESULTS:
        result.update(status="timed_out", truncated=True, timeout_seconds=timeout_seconds,
                      timeout_scope="whole_evaluation_wall_time",
                      truncation_reason="evaluation_time_limit", timeout_enforced_by="supervisor",
                      finished_at=datetime.now(timezone.utc).isoformat(), wall_s=wall_s)
        result.pop("error", None)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        evaluator._write_json(summary_path, result)
    return result


def run_batch(args, jobs):
    output = _output_directory(args)
    state = _state(args, jobs)
    state.update(status="running", output_dir=str(output), pid=os.getpid())
    started = time.perf_counter()
    _save(output, state)
    print("batch={} evaluations={} reused={} skipped_missing_models={} timeout_seconds={}".format(
        output, state["planned_evaluations"], state["reused_evaluations"],
        state["skipped_missing_models"], args.timeout_seconds), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # The evaluator re-enters the SWIFT runtime itself when needed.
    env.pop("CORENESS_SWIFT_EVAL", None)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[name] = str(args.threads)
    interrupted = False
    index = 0
    for job in jobs:
        if job.get("reused"):
            print("reuse: {} x {} ({})".format(job["dataset"], job["method"], job["status"]), flush=True)
            continue
        if job["status"] in ("skipped_missing_model", "skipped_no_community_score"):
            print("skip: {} x {} ({})".format(job["dataset"], job["method"], job["reason"]),
                  flush=True)
            continue
        index += 1
        result_dir = output / job["dataset"] / job["method"]
        summary_path = result_dir / "summary.json"
        log_path = output / "logs" / (job["dataset"] + "__" + job["method"] + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = evaluation_command(args, job, result_dir)
        job.update(status="running", started_at=datetime.now(timezone.utc).isoformat(),
                   summary=str(summary_path), log=str(log_path), command=command)
        _save(output, state)
        print("[{}/{}] {} x {} log={}".format(
            index, state["planned_evaluations"], job["dataset"], job["method"], log_path), flush=True)
        job_started = time.perf_counter()
        try:
            # Wait and clean up the process group before starting the next model.
            with log_path.open("ab", buffering=0) as log:
                code, exceeded = _run_evaluation(
                    command, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, timeout_seconds=args.timeout_seconds,
                )
            job["returncode"] = code
            result = _result(job, summary_path, exceeded=exceeded,
                             timeout_seconds=args.timeout_seconds,
                             wall_s=time.perf_counter() - job_started)
            job["result"] = result
            if ((code == 0 or exceeded) and result.get("status") in TERMINAL_RESULTS):
                job["status"] = result["status"]
            else:
                job.update(status="failed", error=result.get("error") or
                           "evaluator exited {} with summary status {}".format(
                               code, result.get("status")))
        except KeyboardInterrupt:
            job["status"] = "interrupted"
            interrupted = True
        except Exception as error:
            job.update(status="failed", error="{}: {}".format(type(error).__name__, error))
        finally:
            job.update(finished_at=datetime.now(timezone.utc).isoformat(),
                       wall_s=time.perf_counter() - job_started)
            _save(output, state)
        print("{} x {}: {}{}".format(
            job["dataset"], job["method"], job["status"],
            " (" + job["error"] + ")" if "error" in job else ""), flush=True)
        if interrupted:
            break
    state.update(status="interrupted" if interrupted else (
        "finished_with_failures" if any(job["status"] == "failed" for job in jobs) else (
            "finished_with_time_limits" if any(job["status"] == "timed_out" for job in jobs) else "complete")),
        finished_at=datetime.now(timezone.utc).isoformat(), wall_s=time.perf_counter() - started)
    _save(output, state)
    print("status={} summary={}".format(state["status"], output / "summary.json"), flush=True)
    return 130 if interrupted else (1 if state["status"] == "finished_with_failures" else 0)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    methods = selected_methods(args)
    if len(set(args.datasets)) != len(args.datasets) or len(set(methods)) != len(methods):
        parser.error("dataset and method selections must not contain duplicates")
    if args.candidate_edge_f1_from and "ours" in methods:
        parser.error("candidate-edge-f1-from supports the five baselines")
    if args.full_graph_edge_f1 and "ours" in methods:
        parser.error("full-graph-edge-f1 supports the five link prediction baselines")
    if args.pairs_per_class is not None and (not args.full_graph_edge_f1 or args.pairs_per_class < 1):
        parser.error("pairs-per-class must be positive and requires --full-graph-edge-f1")
    if args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("threads and batch size must be positive")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("max-samples must be positive")
    def valid(value):
        return math.isfinite(value) and value >= 0 and (args.methods == ["eagle_hybrid"] or value <= 1)
    if args.threshold is not None and not valid(args.threshold):
        parser.error("invalid threshold for selected models")
    if args.thresholds is not None:
        if not args.full_graph_edge_f1:
            parser.error("thresholds requires --full-graph-edge-f1")
        if len(set(args.thresholds)) != len(args.thresholds) or not all(map(valid, args.thresholds)):
            parser.error("thresholds must be unique and valid for selected models")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("timeout-seconds must be positive and finite")
    try:
        jobs = plan_jobs(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps(_state(args, jobs), indent=2, sort_keys=True))
        return 0
    return run_batch(args, jobs)


if __name__ == "__main__":
    sys.exit(main())
