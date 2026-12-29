"""Schedule full CPU paper-generator evaluations and compare with the frozen Ours results."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from openpyxl import Workbook
from openpyxl.styles import Font

from scripts import batch2_results as reports, evaluate_communities as evaluator
from scripts import export_batch2_excel as excel
from scripts.baseline_calibration import file_hash
from scripts.batch2_pool import read_kib, HOST_RESERVE_MIB
from scripts.paper_cpu_eval import quality

ROOT = evaluator.ROOT
REFERENCE = ROOT / "outputs/batch2_stack_20261227_015207_b4YS/merged"
COIN = ROOT / "outputs/coin_paper_cpu_20261229_072150_tQwM"
CONFIGS = {"legacy": 0.7, "paper_tcs07": 0.7, "paper": 0.5}
# Current T-PPR rows only. Dispatch larger jobs first when host memory permits.
HOST_GIB = {"Stack": 22, "Wiki-Talk": 6, "LastFM": 2, "Sup-User": 3,
            "Ask-Ub": 3, "Reddit": 2, "Email": 2}


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(Path(path).read_text())


def verified(job):
    path = Path(job["summary"])
    result = load(path)
    expected = {key: job[key] for key in ("dataset", "edge_strategy", "checkpoint", "device",
                                         "query_set_sha256")}
    expected.update(completed_queries=job["planned_queries"],
                    completed_snapshot_updates=job["planned_snapshot_updates"])
    expected.update(method="Ours", split="test", status="complete",
                    metrics_protocol=evaluator.METRICS_PROTOCOL, seed=42)
    if job["edge_strategy"] == "paper":
        expected.update(checkpoint_sha256=job["checkpoint_sha256"], cuda_synchronized=False)
        if not math.isclose(result["tcs_beta"], job["tcs_beta"], abs_tol=1e-7):
            raise ValueError(f"wrong TCS coefficient in {path}")
    for key, value in expected.items():
        if result.get(key, "legacy" if key == "edge_strategy" else None) != value:
            raise ValueError(f"unexpected {key} in {path}")
    plan = load(Path(job["reference"]).with_name("planned_queries.json"))
    records = evaluator._read_records(path.with_name("queries.jsonl"))
    if len(records) != job["planned_queries"] or [
            {k: r[k] for k in ("q", "k", "t")} for r in records] != plan:
        raise ValueError(f"query coverage or ordering changed in {path}")
    scores = quality(records)
    for field in excel.QUALITY:
        if not math.isclose(result["overall"][field], scores["overall"][field], abs_tol=1e-12):
            raise ValueError(f"metric mismatch in {path}: {field}")
    return scores


def plan(output):
    with (REFERENCE / "comparison.csv").open(encoding="utf-8-sig") as stream:
        references = {r["dataset"]: Path(r["summary"]) for r in csv.DictReader(stream)
                      if r["method"] == "Ours"}
    if set(references) != {*HOST_GIB, "Coin"}:
        raise ValueError("missing reference datasets")
    jobs, reused = [], []
    for ds in [*HOST_GIB, "Coin"]:
        source = references[ds]
        old = load(source)
        path = Path(old["checkpoint"])
        digest = load(path.parent / "status.json")["jobs"][ds]["checkpoint_sha256"]
        if file_hash(path) != digest:
            raise ValueError(f"checkpoint changed for {ds}")
        queries, updates, _ = reports.EXPECTED[ds]
        for label, beta in CONFIGS.items():
            reuse = ds == "Coin" or label == "legacy"
            where = source if label == "legacy" else (
                (COIN if reuse else output / ds) / label / "summary.json")
            job = dict(dataset=ds, config=label, tcs_beta=beta, reference=str(source),
                       checkpoint=str(path), checkpoint_sha256=digest, summary=str(where),
                       device=old["device"] if label == "legacy" else "cpu",
                       edge_strategy="legacy" if label == "legacy" else "paper",
                       query_set_sha256=old["query_set_sha256"], planned_queries=queries,
                       planned_snapshot_updates=updates, completed_queries=queries if reuse else 0,
                       completed_snapshot_updates=updates if reuse else 0)
            if reuse:
                job.update(status="complete", scores=verified(job))
                reused.append(job)
            else:
                job.update(status="queued", host_mib=HOST_GIB[ds] * 1024,
                           timeout_seconds=(24 if ds == "Stack" else 8) * 3600,
                           log=str(output / "logs" / f"{ds}_{label}.log"))
                jobs.append(job)
    jobs.sort(key=lambda j: (list(HOST_GIB).index(j["dataset"]), j["config"] != "paper"))
    return jobs, reused


def export(output, state):
    by_key = {(j["dataset"], j["config"]): j for j in state["reused"] + state["jobs"]}
    rows, detail = [], []
    wb = Workbook()
    wb.remove(wb.active)
    for ds in reports.EXPECTED:
        for config in CONFIGS:
            job = by_key[ds, config]
            fields = {k: job[k] for k in ("dataset", "edge_strategy", "tcs_beta", "device", "status")}
            scores = job.get("scores", {})
            for k in [None, *excel.KS]:
                group = (scores.get("overall", {}) if k is None else
                         scores.get("per_k", {}).get(str(k), {}))
                row = dict(**fields, samples=group.get("samples"),
                           **{f: group.get(f) for f in excel.QUALITY})
                if k is None:
                    rows.append(row)
                else:
                    detail.append(dict(k=k, **row))
    reports.write_csv(output / "comparison.csv", rows)
    reports.write_csv(output / "per_k.csv", detail)
    for field, name in excel.QUALITY.items():
        ws = wb.create_sheet(name)
        ws.freeze_panes = "B2"
        ws.sheet_view.showGridLines = False
        ws.append(["数据集", "原方案 · TCS 0.7", "论文方案 · TCS 0.7", "论文方案 · TCS 0.5"])
        for cell in ws[1]:
            ws.column_dimensions[cell.column_letter].width = 24
            cell.fill, cell.alignment = excel.HEADER, excel.CENTER
            cell.font = Font(bold=True, color="FFFFFFFF")
        for ds in reports.EXPECTED:
            values = [by_key[ds, c].get("scores", {}).get("overall", {}).get(field) for c in CONFIGS]
            ws.append([ds, *values])
            for cell in ws[ws.max_row]:
                cell.alignment, cell.border = excel.CENTER, excel.RULE
                if cell.column > 1:
                    cell.number_format = "0.00%"
                    if None not in values and cell.value == max(values):
                        cell.fill = excel.BEST
                        cell.font = Font(bold=True)
    temp = output / "comparison.tmp.xlsx"
    wb.save(temp)
    temp.replace(output / "comparison.xlsx")


def capacity(running):
    free = read_kib("/proc/meminfo", "MemAvailable") - HOST_RESERVE_MIB
    for job, proc in running:
        try:
            used = read_kib(f"/proc/{proc.pid}/status", "RssAnon")
        except (OSError, ValueError):
            used = 0
        free -= max(0, job["host_mib"] - used)
    return free


def start(job):
    log = Path(job["log"])
    request = log.with_suffix(".json")
    evaluator._write_json(request, job)
    command = [sys.executable, "-B", "-u", "-m", "scripts.paper_cpu_eval", str(request)]
    with log.open("x") as stream:
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
    job.update(status="running", started_at=now(), pid=proc.pid)
    print(now(), "started", job["dataset"], job["config"], proc.pid, flush=True)
    return proc


def refresh(job, proc):
    code = proc.poll()
    summary = Path(job["summary"])
    result = load(summary) if summary.is_file() else {}
    for key in ("completed_queries", "completed_snapshot_updates", "active_t", "phase",
                "component_cache_hits", "wall_s"):
        if key in result:
            job[key] = result[key]
    if code is None:
        return False
    job.update(returncode=code, finished_at=now())
    if code == 0 and result.get("status") == "complete":
        try:
            job.update(scores=verified(job), status="complete")
        except (ValueError, KeyError, OSError) as exc:
            job.update(status="failed", error=repr(exc))
    else:
        job.update(status="timed_out" if result.get("status") == "timed_out" else "failed",
                   error=result.get("error", f"worker exited {code}"))
    print(now(), job["status"], job["dataset"], job["config"], job.get("error", ""), flush=True)
    return True


def dispatch(output, jobs, reused, workers):
    (output / "logs").mkdir()
    state = dict(started_at=now(), pid=os.getpid(), device="cpu", max_workers=workers,
                 host_reserve_mib=HOST_RESERVE_MIB, jobs=jobs, reused=reused,
                 planned_queries=sum(j["planned_queries"] for j in jobs))
    running = []
    changed = True
    while True:
        for job, proc in list(running):
            if refresh(job, proc):
                running.remove((job, proc))
                changed = True
        while len(running) < workers:
            available = capacity(running)
            job = next((j for j in jobs if j["status"] == "queued" and j["host_mib"] <= available), None)
            if job is None:
                break
            proc = start(job)
            running.append((job, proc))
            changed = True
        counts = Counter(j["status"] for j in jobs)
        finished = not running and not counts["queued"]
        state.update(updated_at=now(), counts=dict(counts),
                     completed_queries=sum(j["completed_queries"] for j in jobs), status="running")
        if finished:
            state.update(finished_at=now(), status="complete" if counts["complete"] == len(jobs) else "failed")
        evaluator._write_json(output / "summary.json", state)
        if changed or finished:
            export(output, state)
            changed = False
        if finished:
            print(now(), state["status"], dict(counts), flush=True)
            return int(state["status"] != "complete")
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2", NUMBA_NUM_THREADS="2")
    output = args.output_dir.resolve() if args.output_dir else ROOT / "outputs"
    jobs, reused = plan(output)
    if args.dry_run:
        for j in jobs:
            print(j["dataset"], j["config"], j["planned_queries"], j["device"])
        print("planned queries", sum(j["planned_queries"] for j in jobs))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    if any(p.name != "nohup.log" for p in output.iterdir()):
        parser.error("use a new output directory")
    return dispatch(output, jobs, reused, args.workers)


if __name__ == "__main__":
    sys.exit(main())
