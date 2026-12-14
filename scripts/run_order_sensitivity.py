"""Sweep structural order and T-PPR neighbor count for Ours."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
from itertools import product
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from scripts import evaluate_communities as evaluation


MODULE = "scripts.run_order_sensitivity"
DATASETS = ("email", "reddit")
ORDERS = (2, 3, 4, 5)
KS_VALUES = tuple(range(20, 61, 10))
SEED = 42
THREADS = 2
GROUP_TIMEOUT_SECONDS = 10 * 60 * 60
TIMEOUT_EXIT_CODE = 124
OVERALL_METRICS = {
    "node_f1": "mean_f1",
    "node_jaccard": "mean_jaccard",
    "edge_f1": "mean_edge_f1",
    "edge_jaccard": "mean_edge_jaccard",
    "mean_query_s": "mean_query_s",
}
TIME_METRICS = ("offline_training_s", "mean_snapshot_update_s")
CSV_FIELDS = ("dataset", "order", "ks", "seed", "status", "phase", "wall_s", "error")
FINISHED = {"complete", "timed_out", "failed", "interrupted"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _load_cohorts():
    from datasets.dataset_builder import load_time_slice_manifest

    parser = evaluation.build_parser()
    cohorts = {}
    for dataset in DATASETS:
        source, configuration = evaluation.DATASETS[dataset]
        slices = evaluation.ROOT / "data" / source / "time_slices" / configuration
        spec = {"slices_dir": str(slices.resolve())}
        manifest = load_time_slice_manifest(slices)
        samples, cohort = evaluation._cohort(spec, parser.parse_args([dataset, "ours"]))
        if not samples:
            raise ValueError(f"{dataset} has no test queries")
        end_t = cohort["snapshot_count"] - 2
        cohorts[dataset] = dict(
            cohort, **spec,
            snapshot_edges=sum(item["edge_count"] for item in manifest["slices"]),
            snapshot_update_start_t=cohort["start_t"], snapshot_update_end_t=end_t,
            planned_snapshot_updates=end_t - cohort["start_t"] + 1,
        )
    return cohorts


def _ordered_jobs(cohorts):
    jobs = [
        dict(dataset=dataset, order=order, ks=ks, seed=SEED, status="queued",
             estimated_work=(order - 1) * ks * cohorts[dataset]["snapshot_edges"])
        for dataset, order, ks in product(cohorts, ORDERS, KS_VALUES)
    ]
    return sorted(jobs, key=lambda job: (
        job["estimated_work"], job["order"], job["ks"],
        cohorts[job["dataset"]]["snapshot_edges"], job["dataset"],
    ))


def _metrics(summary, cohort):
    if summary.get("metrics_protocol") != evaluation.METRICS_PROTOCOL:
        raise ValueError("unexpected evaluation metric protocol")
    if (summary.get("status") != "complete" or summary.get("truncated")
            or summary.get("snapshot_updates_status") != "complete"):
        raise ValueError("incomplete evaluation")
    expected = {
        "planned_queries": cohort["planned_queries"],
        "completed_queries": cohort["planned_queries"],
        "planned_query_set_sha256": cohort["query_set_sha256"],
        "query_set_sha256": cohort["query_set_sha256"],
        "snapshot_update_start_t": cohort["snapshot_update_start_t"],
        "snapshot_update_end_t": cohort["snapshot_update_end_t"],
        "planned_snapshot_updates": cohort["planned_snapshot_updates"],
        "completed_snapshot_updates": cohort["planned_snapshot_updates"],
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"evaluation {key} differs from the shared test cohort")
    metrics = {key: summary["overall"][source] for key, source in OVERALL_METRICS.items()}
    metrics.update({key: summary[key] for key in TIME_METRICS})
    for key, value in metrics.items():
        if value is None or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid or missing metric {key}")
    return metrics


def _write_results(run_dir, state, *, initial=False):
    status_path = run_dir / "status.json"
    if initial:
        with status_path.open("x", encoding="utf-8") as output:
            json.dump(state, output, indent=2, sort_keys=True)
            output.write("\n")
    else:
        evaluation._write_json(status_path, state)
    columns = [*CSV_FIELDS, *OVERALL_METRICS, *TIME_METRICS]
    temporary = run_dir / "metrics.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for job in state["jobs"]:
            if job["status"] in FINISHED:
                row = {key: job.get(key) for key in CSV_FIELDS}
                writer.writerow({**row, **job.get("metrics", {})})
    temporary.replace(run_dir / "metrics.csv")


def _train_command(job, checkpoint, slices, device):
    return [
        sys.executable, "-u", "-m", "training.ours", str(slices),
        "--output", str(checkpoint), "--device", device, "--seed", str(job["seed"]),
        "--train-ratio", "0.7", "--val-ratio", "0.15", "--batch-size", "128",
        "--order", str(job["order"]), "--top-l", str(job["ks"]),
        "--t-ppr-internal-top-k", str(job["ks"]), "--fresh-features",
    ]


def _check_checkpoint(path, job):
    import torch

    checkpoint = torch.load(path, map_location="cpu")
    order, ks, seed = job["order"], job["ks"], job["seed"]
    features = checkpoint["feature_config"]
    if (checkpoint["model_config"]["order"], checkpoint["training_config"]["seed"],
            features["order"], features["top_l"], features["t_ppr_internal_top_k"]) != (
            order, seed, order, ks, ks):
        raise ValueError("checkpoint order, ks, or seed differs from the job configuration")


def _run_worker(job, job_dir, slices, device, deadline):
    dataset = job["dataset"]
    checkpoint = job_dir / f"{dataset}.pt"
    command = _train_command(job, checkpoint, slices, device)
    training = dict(job, command=command, checkpoint=str(checkpoint), status="training")
    progress = {"phase": "training", "jobs": {dataset: training}}
    record_path = job_dir / "status.json"
    try:
        with (job_dir / "train.log").open("w", encoding="utf-8") as log:
            training["started_at"] = _now()
            evaluation._write_json(record_path, progress)
            try:
                # The training process inherits the worker's process group.
                subprocess.run(command, cwd=evaluation.ROOT, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            finally:
                training["finished_at"] = _now()

        _check_checkpoint(checkpoint, job)
        training["status"] = "complete"
        progress["phase"] = "evaluating"
        evaluation._write_json(record_path, progress)
        print(f'{dataset} order={job["order"]} ks={job["ks"]} evaluating', flush=True)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return TIMEOUT_EXIT_CODE
        args = evaluation.build_parser().parse_args([
            dataset, "ours", "--device", device, "--seed", str(job["seed"]),
            "--threads", str(THREADS), "--batch-size", "512",
            "--timeout-seconds", str(remaining),
            "--output-dir", str(job_dir / "evaluation"),
        ])
        spec = dict(dataset=dataset, method="ours", slices_dir=str(slices),
                    checkpoint=str(checkpoint))
        with (job_dir / "evaluation.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                return evaluation.run_evaluation(args, spec=spec)
    except Exception as error:
        if training["status"] == "training":
            training["status"] = "failed"
        progress["error"] = str(error)
        evaluation._write_json(record_path, progress)
        traceback.print_exc()
        return 1


def _worker_main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("order", type=int, choices=ORDERS)
    parser.add_argument("ks", type=int, choices=KS_VALUES)
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("slices", type=Path)
    parser.add_argument("device")
    parser.add_argument("deadline", type=float)
    args = parser.parse_args(argv)
    job = dict(dataset=args.dataset, order=args.order, ks=args.ks, seed=SEED)
    return _run_worker(job, args.job_dir, args.slices, args.device, args.deadline)


def _worker_command(job, job_dir, slices, device, deadline):
    return [sys.executable, "-u", "-m", MODULE, "_worker", job["dataset"],
            str(job["order"]), str(job["ks"]), str(job_dir), slices, device, str(deadline)]


def _supervise(command, env, deadline):
    process = subprocess.Popen(command, cwd=evaluation.ROOT, env=env, start_new_session=True,
                               stdin=subprocess.DEVNULL)
    timed_out = False
    try:
        process.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # The same hard cutoff covers training, evaluation, and their descendants.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
    return process.returncode, timed_out


def _record_outcome(job, job_dir, cohort, code, timed_out):
    progress_path = job_dir / "status.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    job["phase"] = progress.get("phase", "training")
    summary_path = job_dir / "evaluation" / "summary.json"
    if summary_path.exists():
        job["evaluation_summary"] = str(summary_path)
    if timed_out or code == TIMEOUT_EXIT_CODE:
        job.update(status="timed_out", error="shared training and evaluation time limit reached")
        return

    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if summary.get("status") == "timed_out":
        job.update(status="timed_out", error="evaluation used the remaining time budget")
    elif code:
        message = progress.get("error") or summary.get("reason") or f"worker exited with code {code}"
        job.update(status="failed", error=message)
    else:
        job.update(status="complete", metrics=_metrics(summary, cohort))


def run(run_dir, device, *, timeout_seconds=GROUP_TIMEOUT_SECONDS):
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "status.json").exists():
        raise FileExistsError(f"results already exist in {run_dir}")
    cohorts = _load_cohorts()
    jobs = _ordered_jobs(cohorts)
    env = dict(os.environ, PYTHONHASHSEED=str(SEED))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[name] = str(THREADS)
    state = {
        "status": "running", "started_at": _now(), "pid": os.getpid(), "device": device,
        "group_timeout_s": timeout_seconds, "cohorts": cohorts, "jobs": jobs,
        "metrics_protocol": evaluation.METRICS_PROTOCOL,
    }
    _write_results(run_dir, state, initial=True)
    print(f"{run_dir} jobs={len(jobs)} timeout_s={timeout_seconds}", flush=True)
    for index, job in enumerate(jobs, start=1):
        dataset, order, ks = job["dataset"], job["order"], job["ks"]
        job_dir = run_dir / dataset / f"order_{order}" / f"ks_{ks}"
        job_dir.mkdir(parents=True)
        cohort = cohorts[dataset]
        job.update(status="running", directory=str(job_dir), started_at=_now())
        _write_results(run_dir, state)
        label = f"{index}/{len(jobs)} {dataset} order={order} ks={ks}"
        print(f"{label} training", flush=True)
        started = time.monotonic()
        try:
            deadline = started + timeout_seconds
            command = _worker_command(job, job_dir, cohort["slices_dir"], device, deadline)
            code, timed_out = _supervise(command, env, deadline)
            _record_outcome(job, job_dir, cohort, code, timed_out)
        except KeyboardInterrupt:
            job["status"] = state["status"] = "interrupted"
        except Exception as error:
            job.update(status="failed", error=str(error))
            traceback.print_exc()
        job.update(finished_at=_now(), wall_s=time.monotonic() - started)
        if state["status"] == "interrupted":
            state["finished_at"] = job["finished_at"]
            _write_results(run_dir, state)
            return 130
        _write_results(run_dir, state)
        print(f'{label} {job["status"]} ({job["wall_s"]:.2f}s)', flush=True)
    complete = all(job["status"] == "complete" for job in jobs)
    state.update(status="complete" if complete else "finished_with_failures", finished_at=_now())
    _write_results(run_dir, state)
    return 0 if complete else 1


def _interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_worker"]:
        return _worker_main(argv[1:])

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Run in the background with python -m {MODULE} --background.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--background", action="store_true", help="launch the runner with nohup")
    mode.add_argument("--dry-run", action="store_true", help="print the ordered queue")
    args = parser.parse_args(argv)
    if args.dry_run:
        jobs = _ordered_jobs(_load_cohorts())
        print(f"{len(jobs)} jobs with {GROUP_TIMEOUT_SECONDS} seconds per job")
        print("index\tdataset\torder\tks\testimated_work")
        for index, job in enumerate(jobs, start=1):
            print(f'{index}\t{job["dataset"]}\t{job["order"]}\t{job["ks"]}\t{job["estimated_work"]}')
        return 0
    if args.output_dir is None:
        results = evaluation.ROOT / "results"
        results.mkdir(exist_ok=True)
        args.output_dir = Path(tempfile.mkdtemp(prefix="order_ks_sensitivity_", dir=results))
    output = args.output_dir.resolve()
    if args.background:
        output.mkdir(parents=True, exist_ok=True)
        if (output / "status.json").exists():
            raise FileExistsError(f"results already exist in {output}")
        with (output / "driver.log").open("xb") as log:
            command = ["nohup", sys.executable, "-u", "-m", MODULE,
                       "--device", args.device, "--output-dir", str(output)]
            worker = subprocess.Popen(command, cwd=evaluation.ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"{output} pid={worker.pid}")
        return 0
    signal.signal(signal.SIGTERM, _interrupt)
    return run(output, args.device)


if __name__ == "__main__":
    sys.exit(main())
