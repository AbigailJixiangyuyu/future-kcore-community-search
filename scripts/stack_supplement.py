"""Schedule the missing Stack/Ours test suffix and report the two runs separately and together."""

import json
from pathlib import Path

from scripts import batch2_results as reports, evaluate_communities as single
from scripts.baseline_calibration import file_hash
from scripts.evaluation_resources import empty_report

BUDGET = 3 * 60 * 60


def _read(job, status):
    path = Path(job["summary"])
    result = json.loads(path.read_text())
    if job["status"] != status or result["status"] != status or job["result"] != result:
        raise ValueError(f"expected a finalized {status} result at {path}")
    reports.validate_result(job, result)
    queries = single._read_records(path.parent / "queries.jsonl")
    updates = single._read_records(path.parent / "snapshot_updates.jsonl")
    if len(queries) != result["completed_queries"] or len(updates) != result["completed_snapshot_updates"]:
        raise ValueError("record counts differ from the saved summary")
    return queries, updates


def _source(directory):
    jobs = json.loads((directory / "summary.json").read_text())["jobs"]
    original, = [j for j in jobs if (j["dataset"], j["method"]) == ("Stack", "Ours")]
    if (original["start_t"] != original["split_input_start_t"] or original["split"] != "test"
            or original["snapshot_update_end_t"] != original["split_input_end_t"]
            or (original["planned_queries"], original["planned_snapshot_updates"]) != reports.EXPECTED["Stack"][:2]):
        raise ValueError("expected the original full Stack test window")
    plan = json.loads(Path(original["summary"]).with_name("planned_queries.json").read_text())
    return jobs, original, plan


def plan_job(source, args):
    from community.evaluation import BATCH_SIZES

    _, old, plan = _source(source)
    done, updates = _read(old, "timed_out")
    missing = plan[len(done):]
    if not done or not missing or done[-1]["t"] >= missing[0]["t"]:
        raise ValueError("supplement requires a timeout at a whole-snapshot query boundary")
    args.start_t = missing[0]["t"]
    if updates[-1]["t"] not in (args.start_t - 1, args.start_t):
        raise ValueError("unexpected snapshot update boundary")
    spec = single.resolve_spec("Stack", "Ours", checkpoint=old["checkpoint"])
    spec["edge_strategy"] = old.get("edge_strategy", single.DEFAULT_EDGE_STRATEGY)
    if (file_hash(spec["checkpoint"]) != old["checkpoint_sha256"]
            or spec["slices_dir"] != old["slices_dir"]
            or BATCH_SIZES["Ours"] != old["inference_batch_size"]):
        raise ValueError("Stack inputs have changed")
    samples, cohort = single._cohort(spec, args)
    if [(r["t"], r["k"], r["query"]) for r in samples] != [(r["t"], r["k"], r["q"]) for r in missing]:
        raise ValueError("supplement does not match the missing ordered queries")
    return dict(**spec, **cohort, **single.training_time_metrics(spec),
                checkpoint_sha256=old["checkpoint_sha256"], feature_config=old["feature_config"],
                inference_batch_size=old["inference_batch_size"], timeout_seconds=args.timeout_seconds,
                phase=1, status="queued", attempts=[])


def _memory(parts):
    report = empty_report()
    report["pids"] = [part["pid"] for part in parts]
    report["gpu_source"] = parts[0]["gpu_source"]
    for name, phase in report["phases"].items():
        values = [part["phases"][name] for part in parts]
        peaks = [v["peak_gpu_memory_mib"] for v in values if v["peak_gpu_memory_mib"] is not None]
        phase.update(samples=sum(v["samples"] for v in values), peak_gpu_memory_mib=max(peaks, default=None))
    return report


def merge(output, state):
    """Keep the timed-out batch intact. Publish combined metrics only after full validation."""
    jobs, old, plan = _source(Path(state["stack_source"]))
    new, = state["jobs"]
    if (new["checkpoint_sha256"] != old["checkpoint_sha256"] or new["checkpoint"] != old["checkpoint"]
            or new.get("edge_strategy", single.DEFAULT_EDGE_STRATEGY)
            != old.get("edge_strategy", single.DEFAULT_EDGE_STRATEGY)
            or new["inference_batch_size"] != old["inference_batch_size"] or new["split"] != old["split"]):
        raise ValueError("supplement inputs differ from the original")
    prefix, first_updates = _read(old, "timed_out")
    suffix, last_updates = _read(new, "complete")
    queries = prefix + suffix
    if [{k: r[k] for k in ("t", "k", "q")} for r in queries] != plan:
        raise ValueError("combined queries differ from the original ordered plan")
    # The original run may have updated the next snapshot before timing out on its first query.
    overlap = first_updates[-1]["t"] == last_updates[0]["t"]
    updates = first_updates + last_updates[int(overlap):]
    if [r["t"] for r in updates] != list(range(old["start_t"], old["snapshot_update_end_t"] + 1)):
        raise ValueError("missing or duplicate snapshot updates")

    merged = output / "merged"
    directory = merged / "Stack" / "Ours"
    directory.mkdir(parents=True, exist_ok=True)
    single._write_json(directory / "planned_queries.json", plan)
    for name, rows in (("queries", queries), ("snapshot_updates", updates)):
        path = directory / (name + ".jsonl")
        temp = path.with_suffix(".jsonl.tmp")
        temp.write_text("".join(json.dumps(row) + "\n" for row in rows))
        temp.replace(path)
    single._write_json(directory / "resource_peaks.json",
                       _memory([j["result"]["gpu_memory"] for j in (old, new)]))
    result = {k: v for k, v in old["result"].items()
              if not k.startswith("timeout_") and k not in (
                  "truncation_reason", "active_t", "supervisor_wall_s", "load_s",
                  "initialization_s", "history_initialization_s")}
    result.update(status="complete", phase="finished", truncated=False,
                  finished_at=new["finished_at"], wall_s=old["wall_s"] + new["wall_s"],
                  wall_scope="sum_of_both_runs_including_history_replay",
                  source_summaries=[old["summary"], new["summary"]], original_status=old["status"],
                  duplicate_update_omitted_t=last_updates[0]["t"] if overlap else None)
    single.summarize_progress(result, directory)
    result["gpu_memory"]["peak_scope"] = "maximum_observed_across_both_runs"
    path = directory / "summary.json"
    reports.validate_result(dict(old, summary=str(path)), result)
    single._write_json(path, result)

    # Stack has no baseline, so it never contributes a row to the common-query comparisons.
    combined = {k: old[k] for k in ("dataset", "method", "phase", "training_status", "offline_training_s",
                                    "checkpoint", "planned_queries", "planned_snapshot_updates")}
    combined.update(status="complete_supplemented", result=result, summary=str(path),
                    edge_strategy=old.get("edge_strategy", single.DEFAULT_EDGE_STRATEGY),
                    attempts=old["attempts"] + new["attempts"], wall_s=result["wall_s"],
                    started_at=old["started_at"], finished_at=new["finished_at"])
    reports.export_progress(merged, [combined if j is old else j for j in jobs])
    return path
