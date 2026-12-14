#!/usr/bin/env python3
"""Calibrate on validation, then measure held-out edge and community quality."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate_communities as evaluator, full_graph_edge_f1
from scripts.evaluate_communities_batch import _run_evaluation
from scripts.evaluation_timeout import FINALIZE_GRACE_SECONDS
from methods.baseline_names import FORMAL, AVAILABLE


PROTOCOL = "two_stage_validation_f1_v2"
METHODS = FORMAL
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
TIE_ORDER = (0.5, 0.4, 0.6, 0.3, 0.7)
PAIRS_PER_CLASS = 1000
SEED = 42
STAGE_LIMIT_SECONDS = 3 * 60 * 60
STAGES = ("sweep", "community")
REUSABLE = {"complete", "timed_out", "no_samples"}


def _options(args):
    return {
        "device": args.device, "threads": args.threads, "seed": SEED,
        "legacy_thresholds": list(THRESHOLDS), "legacy_tie_order": list(TIE_ORDER),
        "legacy_sweep": args.legacy_sweep,
        "smoke_batch": str(args.smoke_batch.resolve()) if args.smoke_batch else None,
        "pairs_per_class": PAIRS_PER_CLASS, "stage_limit_seconds": STAGE_LIMIT_SECONDS,
        "sweep_protocol": full_graph_edge_f1.SAMPLED_PROTOCOL,
        "community_protocol": evaluator.METRICS_PROTOCOL,
    }


def _fingerprints(paths):
    fingerprints = {}
    for path in paths:
        try:
            stat = Path(path).stat()
        except FileNotFoundError:
            fingerprints[str(path)] = None
        else:
            fingerprints[str(path)] = [stat.st_size, stat.st_mtime_ns]
    return fingerprints


def _plan(args):
    datasets = []
    for dataset in dict.fromkeys(args.datasets):
        source, config = evaluator.DATASETS[dataset]
        manifest_path = ROOT / "data" / source / "time_slices" / config / "metadata.json"
        try:
            manifest = json.loads(manifest_path.read_text())
            size = int(manifest["written_edge_count"])
            count = len(manifest["slices"])
            planned = count - 1 - int(0.85 * count)
            if planned < 1:
                raise ValueError("final 15% contains no next-snapshot queries")
            query_path = manifest_path.parent / "community_eval" / (manifest["dataset"] + ".pkl")
        except (OSError, KeyError, TypeError, ValueError) as error:
            datasets.append((math.inf, dataset, None, (), str(error)))
        else:
            datasets.append((size, dataset, planned, (manifest_path, query_path), None))
    jobs = []
    for size, dataset, planned, dataset_paths, error in sorted(datasets):
        for method in dict.fromkeys(args.methods):
            if args.smoke_batch:
                path = args.smoke_batch / "jobs" / f"{method}__{dataset}.json"
                training = json.loads(path.read_text())
                if not training.get("smoke") or training["status"] != "complete":
                    raise ValueError(f"expected a completed smoke training job: {path}")
                spec = evaluator.resolve_spec(dataset, method, checkpoint=training["checkpoint"])
                planned = min(1, planned) if planned is not None else None
            else:
                spec = evaluator.resolve_spec(dataset, method)
            job = {**spec, "written_edge_count": size if math.isfinite(size) else None,
                   "validation": method in FORMAL and not args.legacy_sweep,
                   "planned_snapshots": planned}
            if error:
                initial = {"status": "failed", "reason": "slice manifest: " + error}
                job.update(sweep=initial, community={"status": "skipped_no_threshold"})
            elif spec["checkpoint"] is None:
                initial = {"status": "skipped_missing_model", "reason": "no existing checkpoint"}
                job.update(sweep=dict(initial), community=dict(initial))
            else:
                paths = [*dataset_paths, spec["checkpoint"]]
                paths.extend(spec[key] for key in ("config", "model_source") if key in spec)
                job.update(input_files=_fingerprints(paths),
                           sweep={"status": "pending"}, community={"status": "pending"})
            jobs.append(job)
    return jobs


def _score(value):
    if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("expected a finite F1 in [0, 1]")
    return value


def _read_result(job, stage, run):
    """Read the last atomic worker summary, including a prefix left by a hard stop."""
    path = Path(run["summary"])
    exceeded = run.get("supervisor_timed_out", False)
    if not path.is_file() and exceeded:
        return {**run, "status": "timed_out", "completed": 0,
                "planned": job["planned_snapshots"] if stage == "sweep" else None,
                "reason": "time limit reached before the worker wrote its summary"}
    result = json.loads(path.read_text())
    protocol = full_graph_edge_f1.SAMPLED_PROTOCOL if stage == "sweep" else evaluator.METRICS_PROTOCOL
    expected = {"dataset": job["dataset"], "method": job["method"],
                "metrics_protocol": protocol, "seed": SEED}
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("worker summary does not match the planned evaluation")

    status = result["status"]
    if exceeded and status in {"running", "complete", "no_samples"}:
        status = "timed_out"
    elif status not in REUSABLE or (run.get("returncode", 0) and status != "timed_out"):
        status = "failed"
    suffix = "snapshots" if stage == "sweep" else "queries"
    completed = result["completed_" + suffix]
    planned = result.get("planned_" + suffix, job["planned_snapshots"] if stage == "sweep" else None)
    if (type(completed) is not int or completed < 0
            or (planned is not None and (type(planned) is not int or not 0 <= completed <= planned))
            or (status == "complete" and (planned is None or completed != planned))
            or (status == "no_samples" and completed > 0)):
        raise ValueError("invalid coverage in worker summary")
    if stage == "sweep" and planned != job["planned_snapshots"]:
        raise ValueError("sweep window differs from the planned window")

    stage_result = {**run, "status": status, "completed": completed, "planned": planned}
    if status == "failed":
        stage_result["reason"] = result.get("error") or result.get("reason") or (
            "worker status={}, exit={}".format(result["status"], run.get("returncode")))
    # An initialization failure or timeout can predate resolving the checkpoint.
    if completed or status in {"complete", "no_samples"}:
        model_fields = ("checkpoint", "zebra_dataset", "config")
        if any(result.get(key) != job.get(key) for key in model_fields):
            raise ValueError("worker summary does not match the pinned model")
        if job["validation"]:
            from scripts.baseline_calibration import calibration_path, file_hash
            digest = file_hash(calibration_path(job))
            if (not result.get("threshold_calibrated") or result.get("calibration_sha256") != digest
                    or (stage == "community" and job["sweep"]["calibration_sha256"] != digest)):
                raise ValueError("validation calibration missing or changed")
            stage_result.update(calibration_sha256=digest, threshold=result["threshold"],
                                validation_f1=_score(result["validation_f1"]),
                                coefficient=result.get("lambda"))
        if stage == "sweep" and not job["validation"] and (result.get("thresholds") != list(THRESHOLDS)
                                 or result.get("pairs_per_class") != PAIRS_PER_CLASS):
            raise ValueError("sweep thresholds or pair budget differ from the plan")
        if stage == "community" and result.get("threshold") != job["selected_threshold"]:
            raise ValueError("community threshold differs from the sweep selection")
    if completed:
        if stage == "sweep" and job["validation"]:
            stage_result["test_f1"] = _score(result["overall"]["mean_sampled_full_graph_edge_f1"])
        elif stage == "sweep":
            by_threshold = result["overall"]["by_threshold"]
            stage_result["f1_by_threshold"] = {
                str(t): _score(by_threshold[str(t)]["mean_sampled_full_graph_edge_f1"])
                for t in THRESHOLDS
            }
        else:
            stage_result.update(point_f1=_score(result["overall"]["mean_f1"]),
                                edge_f1=_score(result["overall"]["mean_edge_f1"]))
    return stage_result


def _select_threshold(job):
    sweep = job["sweep"]
    f1 = sweep.get("f1_by_threshold")
    if job["validation"] and "threshold" in sweep and sweep["status"] in {"complete", "timed_out"}:
        job.update(selected_threshold=sweep["threshold"], threshold_source="validation",
                   validation_f1=sweep["validation_f1"], coefficient=sweep["coefficient"],
                   full_graph_edge_f1=sweep.get("test_f1"))
    elif sweep["status"] in {"complete", "timed_out"} and f1:
        threshold = max(TIE_ORDER, key=lambda t: f1[str(t)])
        coverage = "complete" if sweep["completed"] == sweep["planned"] else "partial"
        job.update(selected_threshold=threshold, threshold_source=coverage,
                   full_graph_edge_f1=f1[str(threshold)])
    elif job["community"]["status"] == "pending":
        job["community"] = {"status": "skipped_no_threshold",
                            "reason": "no usable completed sweep snapshots"}


def _reuse(jobs, source, options):
    previous = json.loads((source / "summary.json").read_text())
    if previous.get("protocol") != PROTOCOL or previous.get("evaluation_options") != options:
        raise ValueError("resume requires a two-stage run with matching evaluation options")
    by_key = {(job["dataset"], job["method"]): job for job in previous["jobs"]}
    for job in jobs:
        old = by_key.get((job["dataset"], job["method"]))
        if job["sweep"]["status"] != "pending" or not old:
            continue
        if old.get("input_files") != job["input_files"] or old["checkpoint"] != job["checkpoint"]:
            continue
        for stage in STAGES:
            if stage == "community" and ("selected_threshold" not in job or
                    (old.get("selected_threshold"), old.get("threshold_source")) !=
                    (job["selected_threshold"], job["threshold_source"])):
                break
            run = old[stage]
            if run["status"] not in REUSABLE | {"running"}:
                break
            try:
                result = _read_result(job, stage, run)
            except (OSError, KeyError, TypeError, ValueError):
                break
            if result["status"] not in REUSABLE:
                break
            job[stage] = {**result, "reused": True}
            if stage == "sweep":
                _select_threshold(job)


def _write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _persist(output, state):
    thresholds = []
    comparison = []
    for job in state["jobs"]:
        sweep, community = job["sweep"], job["community"]
        common = dict(dataset=job["dataset"], method=job["method"],
                      sweep_status=sweep["status"], completed_snapshots=sweep.get("completed"),
                      planned_snapshots=job["planned_snapshots"])
        for threshold in ([job.get("selected_threshold")] if job["validation"] else THRESHOLDS):
            thresholds.append({**common, "threshold": threshold,
                               "lambda": job.get("coefficient"), "validation_f1": job.get("validation_f1"),
                               "full_graph_edge_f1": (job.get("full_graph_edge_f1") if job["validation"]
                                                      else sweep.get("f1_by_threshold", {}).get(str(threshold)))})
        comparison.append({
            **common, "selected_threshold": job.get("selected_threshold"),
            "threshold_source": job.get("threshold_source"),
            "lambda": job.get("coefficient"), "validation_f1": job.get("validation_f1"),
            "full_graph_edge_f1": job.get("full_graph_edge_f1"),
            "community_point_f1": community.get("point_f1"),
            "community_edge_f1": community.get("edge_f1"),
            "community_status": community["status"], "completed_queries": community.get("completed"),
            "planned_queries": community.get("planned"),
        })
    state["counts"] = {stage: dict(Counter(job[stage]["status"] for job in state["jobs"]))
                       for stage in STAGES}
    _write_csv(output / "thresholds.csv", thresholds)
    _write_csv(output / "comparison.csv", comparison)
    evaluator._write_json(output / "summary.json", state)


def _evaluate(output, state, job, stage):
    stage_dir = output / job["dataset"] / job["method"] / stage
    stage_dir.mkdir(parents=True)
    log = stage_dir / "worker.log"
    # The finalization grace period is part of the stage's three-hour budget.
    soft_limit = STAGE_LIMIT_SECONDS - FINALIZE_GRACE_SECONDS
    options = state["evaluation_options"]
    command = [sys.executable, "-u", str(ROOT / "scripts/evaluate_communities.py"),
               job["dataset"], job["method"], "--output-dir", str(stage_dir),
               "--checkpoint", job["checkpoint"], "--device", options["device"],
               "--threads", str(options["threads"]), "--seed", str(SEED),
               "--timeout-seconds", str(soft_limit)]
    if options["smoke_batch"]:
        command.extend(["--max-samples", "1" if stage == "sweep" else "10"])
    if stage == "sweep":
        command.extend(["--full-graph-edge-f1", "--pairs-per-class", str(PAIRS_PER_CLASS)])
        if job["validation"]:
            command.append("--calibrate")
        else:
            command.extend(["--thresholds", *map(str, THRESHOLDS)])
    elif not job["validation"]:
        command.extend(["--threshold", str(job["selected_threshold"])])
    run = {"status": "running", "summary": str(stage_dir / "summary.json"),
           "log": str(log), "command": command}
    job[stage] = run
    evaluator._write_json(output / "summary.json", state)
    env = os.environ.copy()
    env.pop("CORENESS_SWIFT_EVAL", None)
    started = time.perf_counter()
    try:
        if _fingerprints(job["input_files"]) != job["input_files"]:
            raise ValueError("evaluation inputs changed after planning")
        with log.open("w", encoding="utf-8") as stream:
            code, exceeded = _run_evaluation(command, timeout_seconds=soft_limit, cwd=ROOT,
                                             env=env, stdin=subprocess.DEVNULL,
                                             stdout=stream, stderr=subprocess.STDOUT)
        run.update(returncode=code, supervisor_timed_out=exceeded)
        if _fingerprints(job["input_files"]) != job["input_files"]:
            raise ValueError("evaluation inputs changed while the worker was running")
        job[stage] = _read_result(job, stage, run)
    except KeyboardInterrupt:
        run.update(status="interrupted", reason="batch stopped")
        raise
    except (OSError, KeyError, TypeError, ValueError, subprocess.TimeoutExpired) as error:
        run.update(status="failed", reason="{}: {}".format(type(error).__name__, error))
    finally:
        job[stage]["wall_s"] = time.perf_counter() - started


def _run(output, state):
    jobs = state["jobs"]
    state["status"] = "running"
    _persist(output, state)
    try:
        for index, job in enumerate(jobs, 1):
            for stage in STAGES:
                if job[stage]["status"] != "pending":
                    continue
                label = "[{}/{}] {} x {} {}".format(
                    index, len(jobs), job["dataset"], job["method"], stage)
                print(label + " started", flush=True)
                _evaluate(output, state, job, stage)
                if stage == "sweep":
                    _select_threshold(job)
                _persist(output, state)
                result = job[stage]
                details = " status={}".format(result["status"])
                if result.get("completed") is not None:
                    details += " completed={}/{}".format(result["completed"], result.get("planned"))
                if stage == "sweep" and "selected_threshold" in job:
                    details += " selected_threshold={} ({})".format(
                        job["selected_threshold"], job["threshold_source"])
                print(label + details, flush=True)
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        _persist(output, state)
        print("Interrupted. Results: {}".format(output), flush=True)
        return 130
    statuses = {job[stage]["status"] for job in jobs for stage in STAGES}
    if "failed" in statuses:
        state["status"] = "finished_with_failures"
    elif "timed_out" in statuses:
        state["status"] = "finished_with_timeouts"
    else:
        state["status"] = "complete"
    _persist(output, state)
    print("status={} results={}".format(state["status"], output), flush=True)
    return int("failed" in statuses)


def _interrupt(_signal, _frame):
    raise KeyboardInterrupt()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(evaluator.DATASETS),
                        default=list(evaluator.FORMAL_DATASETS))
    parser.add_argument("--methods", nargs="+", type=str.lower,
                        choices=AVAILABLE, default=list(METHODS))
    parser.add_argument("--legacy-sweep", action="store_true",
                        help="reproduction only: use the old test-window threshold search")
    parser.add_argument("--smoke-batch", type=Path,
                        help="pin isolated one-epoch checkpoints; test one snapshot and ten queries")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, help="new result directory")
    parser.add_argument("--resume-from", type=Path,
                        help="reuse compatible results in a new run directory")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the ordered plan without creating results or running models")
    args = parser.parse_args(argv)
    if args.legacy_sweep and "eagle_hybrid" in args.methods:
        parser.error("eagle_hybrid has no legacy sweep; specify legacy methods explicitly")
    if args.threads < 1:
        parser.error("threads must be positive")
    options = _options(args)
    try:
        jobs = _plan(args)
        source = args.resume_from.resolve() if args.resume_from else None
        if source:
            _reuse(jobs, source, options)
        state = {
            "protocol": PROTOCOL, "status": "planned",
            "created_at": datetime.now(timezone.utc).isoformat(), "evaluation_options": options,
            "resume_from": str(source) if source else None, "total_combinations": len(jobs),
            "available_checkpoints": sum(job["checkpoint"] is not None for job in jobs), "jobs": jobs,
        }
        if args.dry_run:
            print(json.dumps(state, indent=2))
            return 0
        if args.output_dir:
            output = args.output_dir.resolve()
            output.mkdir(parents=True, exist_ok=False)
        else:
            parent = ROOT / "outputs/community_evaluations/batches"
            parent.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = Path(tempfile.mkdtemp(prefix="two-stage-" + stamp + "_", dir=parent))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print("Results: {}".format(output), flush=True)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        return _run(output, state)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
