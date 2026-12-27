"""Evaluate candidate edges on the exact queries in a saved community evaluation."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time
import traceback

from scripts.evaluation_timeout import (
    EvaluationInterrupted, EvaluationTimedOut, evaluation_deadline,
)


PROTOCOL = "candidate_edge_f1_v1"
KS = (3, 4, 5, 6, 7)
EMPTY_QUERY_HASH = hashlib.sha256(b"[]").hexdigest()


def load_reference_jobs(path):
    batch = json.loads(path.read_text())
    jobs = {}
    for job in batch["jobs"]:
        dataset, method = job["dataset"], job["method"]
        if method == "Ours":
            continue
        key = (dataset, method)
        if key in jobs:
            raise ValueError("duplicate dataset/method in reference batch: " + str(key))
        result = job.get("result") or {}
        spec = {"dataset": dataset, "method": method, "checkpoint": job.get("checkpoint")}
        if job["status"] == "skipped_missing_model":
            jobs[key] = dict(spec, status=job["status"], reason="no existing checkpoint")
            continue
        if result.get("overall", {}).get("mean_edge_f1") is None or not result.get(
                "completed_queries"):
            jobs[key] = dict(spec, status="skipped_no_community_score",
                             community_status=job["status"],
                             reason="reference has no completed community edge F1")
            continue
        if (result["status"] != job["status"] or result["status"] not in ("complete", "timed_out")
                or (result["dataset"], result["method"]) != key
                or result["checkpoint"] != spec["checkpoint"]
                or result["query_order"] != "t_then_k_then_q"):
            raise ValueError("inconsistent reference evaluation: " + str(key))
        for name in ("slices_dir", "snapshot_count", "start_t", "max_samples", "threshold",
                     "seed", "threads", "inference_batch_size", "device"):
            spec[name] = result[name]
        for name in ("config", "lambda"):
            if name in result:
                spec[name] = result[name]

        def edge_f1(group):
            return {"samples": group["samples"], "mean_edge_f1": group.get("mean_edge_f1")}

        reference = {name: result[name] for name in (
            "status", "completed_queries", "planned_queries", "query_set_sha256",
            "planned_query_set_sha256",
        )}
        reference.update(summary=job["summary"], overall=edge_f1(result["overall"]),
                         per_k={str(k): edge_f1(result["per_k"][str(k)]) for k in KS})
        jobs[key] = dict(spec, status="queued", community_reference=reference)
    return jobs


def select_reference_queries(job):
    from community.evaluation import select_samples
    from datasets.baseline_eval import query_set_sha256

    cohort, _, snapshot_count = select_samples(
        job["slices_dir"], start_t=job["start_t"], max_samples=job["max_samples"],
    )
    reference = job["community_reference"]
    if (snapshot_count != job["snapshot_count"] or len(cohort) != reference["planned_queries"]
            or query_set_sha256(cohort) != reference["planned_query_set_sha256"]):
        raise ValueError("planned query cohort differs from the reference evaluation")
    completed = reference["completed_queries"]
    queries = cohort[:completed]
    sizes = Counter(int(sample["k"]) for sample in queries)
    if (len(queries) != completed or query_set_sha256(queries) != reference["query_set_sha256"]
            or reference["overall"]["samples"] != completed
            or any(sizes[k] != reference["per_k"][str(k)]["samples"] for k in KS)):
        raise ValueError("completed query cohort differs from the reference evaluation")
    return queries


def aggregate(records, reference, actual_hash):
    aligned = (bool(records) and len(records) == reference["completed_queries"]
               and actual_hash == reference["query_set_sha256"])

    def group(rows, old):
        mean = math.fsum(row[1] for row in rows) / len(rows) if rows else None
        previous = old.get("mean_edge_f1")
        return {
            "status": "complete" if rows else "no_samples",
            "samples": len(rows),
            "community_samples": old.get("samples", 0),
            "empty_candidate_truth_queries": sum(row[2] for row in rows),
            "mean_candidate_edge_f1": mean,
            "mean_edge_f1": previous,
            "edge_f1_drop_pp": 100.0 * (mean - previous)
            if aligned and mean is not None and previous is not None else None,
        }

    by_k = defaultdict(list)
    for row in records:
        by_k[row[0]].append(row)
    return {
        "pairing_status": "aligned" if aligned else ("not_aligned" if records else "no_samples"),
        "overall": group(records, reference["overall"]),
        "per_k": {str(k): group(by_k[k], reference["per_k"][str(k)]) for k in KS},
    }


def empty_summary(job):
    summary = dict(job, dataset_display_name=job["dataset"],
                   display_name=job["method"],
                   metrics_protocol=PROTOCOL, completed_queries=0,
                   completed_query_time_count=0, query_set_sha256=EMPTY_QUERY_HASH)
    reference = job.get("community_reference")
    if reference:
        summary.update(aggregate([], reference, EMPTY_QUERY_HASH),
                       planned_queries=reference["completed_queries"],
                       planned_query_set_sha256=reference["query_set_sha256"])
    return summary


def run(job, output, *, device, timeout_seconds, write_json, startup_s=0):
    wall_start = time.perf_counter() - startup_s
    summary_path = output / "summary.json"
    summary = empty_summary(job)
    summary.update(created_at=datetime.now(timezone.utc).isoformat(),
                   timeout_seconds=timeout_seconds, truncated=False)
    if job["status"] != "queued":
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(summary_path, summary)
        print("status={} results={}".format(summary["status"], output), flush=True)
        return 0

    reference = job["community_reference"]
    records = []
    queries = []

    def persist():
        completed = queries[:len(records)]
        actual_hash = query_set_sha256(completed) if completed else EMPTY_QUERY_HASH
        summary.update(aggregate(records, reference, actual_hash),
                       completed_queries=len(records), query_set_sha256=actual_hash,
                       completed_query_time_count=len({sample["t"] for sample in completed}),
                       wall_s=time.perf_counter() - wall_start)
        write_json(summary_path, summary)

    summary.update(status="running", phase="validating_reference")
    persist()
    try:
        with evaluation_deadline(timeout_seconds, wall_start):
            import numpy as np
            import torch
            from community.evaluation import build_predictor, synchronize
            from community.metrics import CandidateEdgeTruth
            from community.snapshot_updates import initialize_history, update_snapshot
            from datasets.baseline_eval import query_set_sha256

            queries = select_reference_queries(job)
            if not Path(job["checkpoint"]).is_file():
                raise FileNotFoundError("reference checkpoint: " + job["checkpoint"])
            if device == "auto":
                device = job["device"]
            summary.update(device=device, phase="loading_model")
            if torch.device(device).type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            random.seed(job["seed"])
            np.random.seed(job["seed"])
            torch.manual_seed(job["seed"])
            torch.set_num_threads(job["threads"])
            persist()
            print("{} x {}: {} reference queries, checkpoint={}".format(
                summary["dataset_display_name"], summary["display_name"],
                len(queries), job["checkpoint"]), flush=True)
            predictor = build_predictor(job, device=device, threshold=job["threshold"],
                                        batch_size=job["inference_batch_size"])
            summary["phase"] = "initializing_history"
            persist()
            initialize_history(predictor, job["start_t"], method=job["method"], device=device)

            by_time = defaultdict(list)
            for sample in queries:
                by_time[int(sample["t"])].append(sample)
            for t in range(job["start_t"], int(queries[-1]["t"]) + 1):
                summary.update(phase="snapshot_update", active_t=t)
                persist()
                update_snapshot(predictor, t, method=job["method"], device=device)
                summary["phase"] = "candidate_edges"
                truth = None
                for sample in by_time[t]:
                    q, k = int(sample["query"]), int(sample["k"])
                    nodes, edges = predictor.predict_candidate_edges(q, k, t)
                    synchronize(device)
                    if truth is None:
                        truth = CandidateEdgeTruth(predictor.snapshots[t + 1]["edge_list"])
                    score, empty_truth = truth.f1(nodes, edges)
                    del nodes, edges
                    if time.perf_counter() - wall_start >= timeout_seconds:
                        raise EvaluationTimedOut()
                    records.append((k, score, empty_truth))
                    persist()
                    if len(records) == 1 or len(records) % 100 == 0 or len(records) == len(queries):
                        print("queries={}/{} t={}".format(len(records), len(queries), t), flush=True)
                del truth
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
