"""Replay only missing Batch 2 GPU measurements, keeping the original timings and scores."""

import json
from pathlib import Path
import shutil

from scripts import batch2_results as reports, evaluate_communities as single
from scripts import export_batch2_excel as excel
from scripts.evaluation_resources import PHASES

INTERVAL_S = 0.1


def plan_jobs(source):
    missing = {key: row for key, row in excel.load(source).items() if not row[excel.MEMORY]}
    if not missing:
        raise ValueError("no missing GPU memory peaks")
    jobs = reports.make_plan(only=missing.keys())
    for job in jobs:
        row = missing[job["dataset"], job["method"]]
        original = json.loads(Path(row["summary"]).read_text())
        if job["method"] == "Ours":
            job["edge_strategy"] = original.get("edge_strategy", single.DEFAULT_EDGE_STRATEGY)
        if (original["status"] != "complete" or original["gpu_memory"]["peak_gpu_memory_mib"] is not None
                or original["query_set_sha256"] != job["planned_query_set_sha256"]
                or row["checkpoint"] != job["checkpoint"] or any(row[field] for field in excel.PHASES)):
            raise ValueError(f"inconsistent original measurement: {row['summary']}")
        reports.validate_result(dict(job, summary=row["summary"]), original)
        job.update(original_summary=row["summary"], gpu_sample_interval_s=INTERVAL_S)
    return jobs


def measured_peaks(job):
    result = job["result"]
    memory = result["gpu_memory"]
    if (job["status"] != "complete" or result["status"] != "complete"
            or result["query_set_sha256"] != job["planned_query_set_sha256"]
            or memory["pid"] != job["pid"]
            or memory["gpu_source"] != "nvidia_smi_compute_process_used_gpu_memory"
            or memory["sample_interval_s"] != job["gpu_sample_interval_s"]):
        raise ValueError(f"invalid GPU memory replay: {job['summary']}")
    peaks = {}
    for name in PHASES:
        phase = memory["phases"][name]
        if phase["samples"] < 1 or phase[excel.MEMORY] is None or phase[excel.MEMORY] <= 0:
            raise ValueError(f"missing GPU samples in {name}: {job['summary']}")
        peaks[name + "_peak_mib"] = phase[excel.MEMORY]
    if max(peaks.values()) != memory[excel.MEMORY]:
        raise ValueError("inconsistent replay peak")
    return {**peaks, excel.MEMORY: memory[excel.MEMORY]}


def merge(output, state):
    """Stage an updated pair of tables and a separate provenance file. Leave inputs intact."""
    source = Path(state["memory_source"])
    rows = excel.load(source)
    missing = {key for key, row in rows.items() if not row[excel.MEMORY]}
    sources = []
    for job in state["jobs"]:
        key = job["dataset"], job["method"]
        if key not in missing or rows[key]["summary"] != job["original_summary"]:
            raise ValueError(f"unexpected GPU memory replacement for {key}")
        missing.remove(key)
        rows[key].update(measured_peaks(job))
        sources.append({k: job[k] for k in ("dataset", "method", "original_summary", "summary", "pid",
                                            "gpu", "gpu_uuid", "gpu_sample_interval_s")})
    if missing:
        raise ValueError(f"unmeasured jobs: {missing}")
    merged = output / "merged"
    merged.mkdir(exist_ok=True)
    shutil.copyfile(source / "per_k.csv", merged / "per_k.csv")
    reports.write_csv(merged / "comparison.csv", list(rows.values()))
    excel.export(merged, merged / "comparison.xlsx")
    single._write_json(merged / "memory_sources.json", sources)
    return merged / "comparison.csv"
