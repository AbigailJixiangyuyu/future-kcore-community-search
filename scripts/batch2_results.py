"""Freeze the formal community test inventory and export comparable Batch 2 results."""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from scripts import baseline_calibration as calibration
from scripts import evaluate_communities as single
from scripts import evaluate_communities_batch as batch
from scripts.evaluation_resources import PHASES

# Per method, in the test window. Missing or extra weights must not change the study.
EXPECTED = {
    "Email": (1978, 22, "Ours DyG TFWave TGN GMixer Zebra EAGLE"),
    "Reddit": (400, 4, "Ours DyG TFWave GMixer Zebra EAGLE"),
    "LastFM": (3200, 34, "Ours TGN GMixer Zebra EAGLE"),
    "Ask-Ub": (4138, 43, "Ours GMixer Zebra EAGLE"),
    "Sup-User": (3166, 52, "Ours GMixer Zebra EAGLE"),
    "Wiki-Talk": (1091, 73, "Ours Zebra EAGLE"),
    "Coin": (3200, 32, "Ours Zebra EAGLE"),
    "Stack": (5900, 59, "Ours"),
}
QUALITY = ("mean_f1", "mean_edge_f1", "mean_jaccard", "mean_edge_jaccard", "mean_query_s")
TERMINAL = (*batch.TERMINAL_RESULTS, "failed")


def make_plan(*, only=None):
    import torch
    from community.evaluation import BATCH_SIZES

    expected = {(d, m) for d, (_, _, methods) in EXPECTED.items() for m in methods.split()}
    # Later baseline supplements are outside this frozen comparison cohort.
    with (single.ROOT / "models/index.csv").open(encoding="utf-8-sig") as stream:
        records = [r for r in csv.DictReader(stream) if r["status"] == "complete"
                   and (r["dataset"], r["method"]) in expected]
    catalog = {(r["dataset"], r["method"]): r for r in records}
    if len(records) != len(expected) or catalog.keys() != expected:
        raise ValueError("catalog does not match the frozen 33-task roster")
    if only is not None and (not only or not set(only) <= expected):
        raise ValueError("expected a nonempty subset of the frozen roster")
    if BATCH_SIZES["EAGLE"] != 65536:
        raise ValueError("preserve the verified EAGLE inference batch size")
    jobs = []
    args = batch.build_parser().parse_args([])
    for dataset, (queries, updates, methods) in EXPECTED.items():
        selected = [m for m in methods.split() if only is None or (dataset, m) in only]
        if not selected:
            continue
        samples, cohort = single._cohort(single.resolve_spec(dataset, "Ours"), args)
        if (len(samples), cohort["planned_snapshot_updates"]) != (queries, updates):
            raise ValueError(f"test coverage changed for {dataset}")
        del samples
        for method in selected:
            row = catalog[dataset, method]
            checkpoint = single.ROOT / row["checkpoint"]
            spec = single.resolve_spec(dataset, method, checkpoint=checkpoint)
            training = single.training_time_metrics(spec)
            if training["training_time_status"] != "available" or training["training_status"] != "complete":
                raise ValueError(f"invalid training history for {checkpoint}")
            if method == "Ours":
                if calibration.file_hash(checkpoint) != row["checkpoint_sha256"]:
                    raise ValueError(f"checkpoint changed: {checkpoint}")
                weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                features = dict(order=4, top_l=20, t_ppr_internal_top_k=20,
                                t_ppr_alpha=.3, t_ppr_beta=.5)
                if (weights["model_config"]["order"] != 4 or
                        not features.items() <= weights["feature_config"].items()):
                    raise ValueError(f"expected m=3, k_s=20 for {checkpoint}")
                spec["feature_config"] = features
            else:
                frozen = calibration.read_calibration(spec)
                path = calibration.calibration_path(spec)
                if (frozen["checkpoint_sha256"] != row["checkpoint_sha256"]
                        or (single.ROOT / row["calibration"]).resolve() != path
                        or (dataset == "Coin" and method == "Zebra" and frozen["threshold"] != 1.)):
                    raise ValueError(f"unexpected calibration for {checkpoint}")
                spec.update({name: frozen[name] for name in ("threshold", "lambda", "validation_f1")})
                spec.update(calibration=str(path), calibration_sha256=calibration.file_hash(path))
            jobs.append(dict(**spec, **training, **cohort, checkpoint_sha256=row["checkpoint_sha256"],
                             phase=2 if method == "EAGLE" else 1,
                             inference_batch_size=BATCH_SIZES[method], status="queued", attempts=[]))
    return jobs


def phase_totals(jobs):
    totals = {}
    for phase in (1, 2):
        group = [j for j in jobs if j["phase"] == phase]
        counts = Counter(j["status"] for j in group)
        totals[str(phase)] = dict(
            jobs=len(group), counts=dict(counts),
            terminal=sum(counts[k] for k in TERMINAL),
            planned_queries=sum(j["planned_queries"] for j in group),
            planned_snapshot_updates=sum(j["planned_snapshot_updates"] for j in group),
            **{field: sum(j.get("result", {}).get(field, 0) for j in group)
               for field in ("completed_queries", "completed_snapshot_updates")},
        )
    return totals


def validate_result(job, result):
    """Only accept records for this checkpoint, calibration and ordered test cohort."""
    from community.snapshot_updates import SNAPSHOT_UPDATE_SCOPE
    from datasets.baseline_eval import query_set_sha256

    fields = ("dataset", "method", "checkpoint", "split", "start_t", "snapshot_update_end_t",
              "planned_queries", "planned_snapshot_updates", "planned_query_set_sha256",
              "inference_batch_size")
    if "t_ppr_beta" in job:
        fields += ("m", "k_s", "t_ppr_alpha", "t_ppr_beta", "tcs_decay")
        if not math.isclose(result.get("tcs_beta", -1), job["t_ppr_beta"], abs_tol=1e-7):
            raise ValueError("TCS and T-PPR do not share the planned beta")
    if job["method"] == "Ours" and job.get("edge_strategy", single.DEFAULT_EDGE_STRATEGY) != (
            result.get("edge_strategy", single.DEFAULT_EDGE_STRATEGY)):
        raise ValueError("result differs from the planned edge strategy")
    if (any(job[k] != result.get(k) for k in fields)
            or result.get("metrics_protocol") != single.METRICS_PROTOCOL
            or result.get("snapshot_update_scope") != SNAPSHOT_UPDATE_SCOPE
            or result.get("device") != "cuda:0" or result.get("threads") != 2
            or result.get("seed") != 42 or result.get("max_samples") is not None
            or (job["method"] != "Ours" and not calibration.calibration_matches_result(job, result))):
        raise ValueError("result differs from the frozen test protocol")
    directory = Path(job["summary"]).parent
    plan = json.loads((directory / "planned_queries.json").read_text())
    order = [(r["t"], r["k"], r["q"]) for r in plan]
    if (order != sorted(order) or len(plan) != job["planned_queries"]
            or query_set_sha256([dict(r, query=r["q"]) for r in plan]) != job["planned_query_set_sha256"]):
        raise ValueError("unexpected query plan")
    queries = single._read_records(directory / "queries.jsonl")
    updates = single._read_records(directory / "snapshot_updates.jsonl")
    if ([(r["t"], r["k"], r["q"]) for r in queries] != order[:len(queries)]
            or [r["t"] for r in updates] != list(range(job["start_t"], job["start_t"] + len(updates)))
            or len(updates) > job["planned_snapshot_updates"]
            or (queries and queries[-1]["t"] >= job["start_t"] + len(updates))):
        raise ValueError("completed records are not a prefix of the test window")
    if result["status"] in ("complete", "no_samples") and (
            len(queries) != len(plan) or len(updates) != job["planned_snapshot_updates"]):
        raise ValueError("incomplete coverage in a finished result")


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def metrics(record):
    return {key: record.get(key) for key in QUALITY}


def export_progress(output, jobs):
    """One row per job. Running jobs retain blank results until their records are checked."""
    comparison, by_k = [], []
    for job in jobs:
        result = job.get("result", {})
        memory = result.get("gpu_memory", {})
        key = {k: job[k] for k in ("dataset", "method", "status")}
        key["edge_strategy"] = (job.get("edge_strategy", single.DEFAULT_EDGE_STRATEGY)
                                if job["method"] == "Ours" else None)
        row = {k: job.get(k) for k in (
            "phase", "training_status", "offline_training_s", "checkpoint", "calibration",
            "threshold", "lambda", "planned_queries", "planned_snapshot_updates",
            "gpu", "gpu_uuid", "pid", "started_at", "finished_at", "wall_s",
            "failure_kind", "error", "summary", "log",
        )}
        row.update({k: result.get(k) for k in (
            "completed_queries", "query_coverage", "completed_snapshot_updates",
            "snapshot_update_coverage", "mean_snapshot_update_s",
        )})
        row.update(metrics(result.get("overall", {})), attempts=len(job["attempts"]),
                   peak_gpu_memory_mib=memory.get("peak_gpu_memory_mib"))
        for phase in PHASES:
            row[phase + "_peak_mib"] = memory.get("phases", {}).get(phase, {}).get("peak_gpu_memory_mib")
        comparison.append({**key, **row})
        for k in range(3, 8):
            rec = result.get("per_k", {}).get(str(k), {})
            by_k.append(dict(**key, k=k, samples=rec.get("samples"), sample_status=rec.get("status"),
                             **metrics(rec)))
    write_csv(output / "comparison.csv", comparison)
    write_csv(output / "per_k.csv", by_k)


def export_common(output, jobs):
    """All-method and Ours-vs-baseline intersections, independently for queries and updates."""
    from community.evaluation import aggregate_records
    from community.snapshot_updates import aggregate_snapshot_updates

    groups = defaultdict(list)
    for job in jobs:
        groups[job["dataset"]].append(job)
    rows = []
    for dataset, group in groups.items():
        if len(group) == 1:
            continue
        queries, updates = {}, {}
        for job in group:
            method = job["method"]
            directory = Path(job["summary"]).parent
            queries[method], updates[method] = {}, {}
            if not job.get("result"):
                continue
            for r in single._read_records(directory / "queries.jsonl"):
                queries[method][r["t"], r["k"], r["q"]] = r
            for r in single._read_records(directory / "snapshot_updates.jsonl"):
                updates[method][r["t"]] = r
        subsets = {"all": list(queries)}
        if len(group) > 2:
            subsets.update({f"Ours+{m}": ["Ours", m] for m in queries if m != "Ours"})
        for scope, methods in subsets.items():
            qkeys = sorted(set.intersection(*(set(queries[m]) for m in methods)))
            times = sorted(set.intersection(*(set(updates[m]) for m in methods)))
            for m in methods:
                agg = aggregate_records([queries[m][key] for key in qkeys])
                update = aggregate_snapshot_updates([updates[m][t] for t in times], len(times))
                for k, rec in {"overall": agg["overall"], **agg["per_k"]}.items():
                    rows.append(dict(dataset=dataset, scope=scope, method=m, k=k,
                                     common_queries=rec["samples"], **metrics(rec),
                                     common_updates=len(times) if k == "overall" else None,
                                     mean_snapshot_update_s=update.get("mean_snapshot_update_s")
                                     if k == "overall" else None))
    if rows:
        write_csv(output / "common.csv", rows)
