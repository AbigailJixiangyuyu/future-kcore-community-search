#!/usr/bin/env python3
"""Run the four-dataset Ours validation sweep; record results without selecting a winner."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate_communities as evaluator
from scripts.cuda_startup import keep_driver, training_command
from scripts.evaluate_communities_batch import _result
from scripts.evaluation_resources import EvaluationResources, SAMPLE_INTERVAL_S
from scripts.evaluation_timeout import EVALUATION_TIMEOUT_SECONDS, wait_for_evaluation
from scripts.training_timeout import TRAINING_TIMEOUT_SECONDS, stop_training_process, wait_for_training

WINDOWS = {"Email": (105, 128), "LastFM": (158, 192),
           "Wiki-Talk": (343, 416), "Coin": (149, 181)}
CONFIGS = ((3, 20), (1, 20), (2, 20), (3, 10), (3, 40))
GRID_SERVERS = {"A": ("Email", "Wiki-Talk"), "B": ("LastFM", "Coin")}
MISSING_CONFIGS = tuple((m, k_s) for m in range(1, 5) for k_s in (10, 20, 30, 40)
                        if (m, k_s) not in CONFIGS)
BUDGET = dict(seed=42, epochs=30, patience=5, batch_size=128,
              learning_rate=0.001, weight_decay=1e-5)
ENV = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
           OPENBLAS_NUM_THREADS="2", NUMBA_NUM_THREADS="2", PYTHONUNBUFFERED="1")
ENV.setdefault("CUDA_VISIBLE_DEVICES", "0")
FIELDS = (
    "dataset", "m", "k_s", "status", "train_status", "train_wall_s",
    "training_peak_gpu_memory_mib", "checkpoint", "evaluation_status",
    "planned_queries", "completed_queries", "query_coverage", "node_f1", "edge_f1",
    "mean_snapshot_update_s", "mean_query_s",
    "planned_snapshot_updates", "completed_snapshot_updates", "snapshot_update_coverage",
    "evaluation_wall_s", "peak_gpu_memory_mib", "evaluation_summary", "error",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def validation_metrics(summary):
    overall = summary["overall"]
    return dict(node_f1=overall.get("mean_f1"), edge_f1=overall.get("mean_edge_f1"),
                mean_snapshot_update_s=summary.get("mean_snapshot_update_s"),
                mean_query_s=overall.get("mean_query_s"))


def verify_checkpoint(job, path):
    from methods.ours import load_hybrid_coreness_model

    _, checkpoint = load_hybrid_coreness_model(str(path), device="cpu")
    expected = {"seed": 42, "order": job["m"] + 1, "top_l": job["k_s"],
                "t_ppr_internal_top_k": job["k_s"], "t_ppr_alpha": 0.3,
                "t_ppr_beta": 0.5, "max_nodes_per_time": 2000}
    for key, settings in (("feature_config", expected), ("training_config", BUDGET)):
        if any(checkpoint[key].get(k) != v for k, v in settings.items()):
            raise ValueError(f"{path}: mismatched {key}")
    if checkpoint["split_config"] != job["split_config"]:
        raise ValueError(f"{path}: mismatched split")


def preflight_queries(spec, reference_dir):
    from community.evaluation import select_samples
    from datasets.baseline_eval import query_set_sha256

    name = spec["dataset"]
    path = reference_dir / name / "m3_ks20" / "eval-01" / "planned_queries.json"
    expected = json.loads(path.read_text())
    samples, _, _ = select_samples(spec["slices_dir"], split="validation")
    actual = [{"q": int(s["query"]), "k": int(s["k"]), "t": int(s["t"])} for s in samples]
    if not expected or actual != expected:
        raise ValueError(f"{name}: local validation query plan differs from {path}")
    return query_set_sha256(samples), len(samples)


def plan(server=None, reference_dir=None):
    from datasets.coreness_prediction_builder import prediction_split_config
    from datasets.dataset_builder import load_time_slice_manifest

    names = GRID_SERVERS[server] if server else WINDOWS
    windows = {name: WINDOWS[name] for name in names}
    configs = MISSING_CONFIGS if server else CONFIGS
    jobs, reference_sets = [], {}
    for name, targets in windows.items():
        spec = evaluator.resolve_spec(name, "Ours")
        slices = spec["slices_dir"]
        manifest = load_time_slice_manifest(slices)
        split = prediction_split_config(len(manifest["slices"]))
        if manifest["dataset"] != name or (split["train_end_t"] + 1, split["fit_end_t"]) != targets:
            raise ValueError(f"{name}: unexpected validation window")
        if server:
            cohort, count = preflight_queries(spec, reference_dir)
            reference_sets[name] = cohort
        for m, k_s in configs:
            job = dict(spec, m=m, k_s=k_s, split_config=split, checkpoint=None,
                       status="queued", train_status="queued", evaluation_status="queued")
            if server:
                job.update(planned_query_set_sha256=cohort, planned_queries=count,
                           planned_snapshot_updates=targets[1] - targets[0] + 1)
            elif (m, k_s) == CONFIGS[0]:
                path = ROOT / "models" / name / "Ours" / "best.pt"
                verify_checkpoint(job, path)
                job.update(checkpoint=str(path), train_status="reused",
                           train_wall_s=evaluator.training_time_metrics(
                               dict(job, checkpoint=str(path)))["offline_training_s"])
            jobs.append(job)
    state = {"status": "planned", "created_at": now(), "split": "validation", "device": "cuda:0",
             "training_budget": BUDGET, "validation_target_windows": windows,
             "metrics_protocol": evaluator.METRICS_PROTOCOL, "gpu_sample_interval_s": SAMPLE_INTERVAL_S,
             "training_timeout_seconds": TRAINING_TIMEOUT_SECONDS,
             "evaluation_timeout_seconds": EVALUATION_TIMEOUT_SECONDS, "jobs": jobs}
    if server:
        state.update(grid_server=server, reference_query_sets=reference_sets)
    return state


def save(output, state):
    state["counts"] = dict(Counter(job["status"] for job in state["jobs"]))
    evaluator._write_json(output / "status.json", state)
    temporary = output / "results.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(state["jobs"])
    temporary.replace(output / "results.csv")


def next_attempt(folder, stage):
    index = 1
    while (path := folder / f"{stage}-{index:02d}").exists():
        index += 1
    path.mkdir(parents=True)
    return path


def worker(command, log, lock):
    return subprocess.Popen(command, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True,
                            pass_fds=(lock.fileno(),))


def failure_status(log_path):
    with log_path.open("rb") as log:
        log.seek(max(0, log_path.stat().st_size - 32768))
        tail = log.read().lower()
    return "out_of_memory" if any(message in tail for message in (
        b"cuda out of memory", b"cuda error: out of memory", b"cublas_status_alloc_failed",
    )) else "failed"


def train(job, directory, lock):
    path, log_path = directory / "best.pt", directory / "train.log"
    command = [sys.executable, "-u", "-m", "training.ours", job["slices_dir"],
               "--output", str(path), "--device", "cuda:0", "--validation-only",
               "--order", str(job["m"] + 1), "--top-l", str(job["k_s"]),
               "--t-ppr-internal-top-k", str(job["k_s"]),
               "--t-ppr-alpha", "0.3", "--t-ppr-beta", "0.5",
               "--train-ratio", "0.7", "--val-ratio", "0.15", "--max-nodes-per-time", "2000"]
    for key, value in BUDGET.items():
        command.extend(("--" + key.replace("_", "-"), str(value)))
    started, wall_start = now(), time.monotonic()
    resources = None
    process = None
    try:
        with log_path.open("wb") as log:
            process = worker(training_command(command), log, lock)
            resources = EvaluationResources(directory / "resource_peaks.json", cuda=True,
                                             write_json=evaluator._write_json, pid=process.pid,
                                             phases=("training",))
            resources.set_phase("training")
            code = wait_for_training(process)
        if code:
            return failure_status(log_path), f"training exited {code}; see {log_path}"
        verify_checkpoint(job, path)
        job["checkpoint"] = str(path)
        evaluator._write_json(directory / "status.json", {"jobs": {job["dataset"]: {
            "checkpoint": str(path), "started_at": started, "finished_at": now(),
            "status": "complete",
        }}})
        return "complete", None
    except subprocess.TimeoutExpired:
        return "timed_out", f"training reached the {TRAINING_TIMEOUT_SECONDS}s limit"
    finally:
        job["train_wall_s"] = time.monotonic() - wall_start
        if process is not None and process.poll() is None:
            stop_training_process(process)
        if resources:
            resources.stop()
            job["training_peak_gpu_memory_mib"] = resources.report["phases"]["training"][
                "peak_gpu_memory_mib"]


def evaluate(job, directory, cohorts, lock):
    command = [sys.executable, "-u", "-m", "scripts.evaluate_communities", job["dataset"], "Ours",
               "--split", "validation", "--device", "cuda:0", "--threads", "2", "--seed", "42",
               "--timeout-seconds", str(EVALUATION_TIMEOUT_SECONDS), "--checkpoint", job["checkpoint"],
               "--output-dir", str(directory)]
    wall_start = time.monotonic()
    log_path = directory / "evaluation.log"
    with log_path.open("wb") as log:
        code, exceeded = wait_for_evaluation(worker(command, log, lock), EVALUATION_TIMEOUT_SECONDS)
    wall_s = time.monotonic() - wall_start
    job["evaluation_wall_s"] = wall_s
    summary = directory / "summary.json"
    if not summary.is_file() and not exceeded:
        return failure_status(log_path), f"evaluation exited {code} without a summary; see {log_path}"
    result = _result(job, summary, exceeded=exceeded, timeout_seconds=EVALUATION_TIMEOUT_SECONDS,
                     wall_s=wall_s)
    job["evaluation_summary"] = str(summary)
    if result["status"] == "timed_out":
        missing = {k: job[k] for k in ("planned_queries", "planned_snapshot_updates")
                   if k in job and result.get(k) is None}
        if missing:
            result.update(missing)
            evaluator.summarize_progress(result, directory)
            evaluator._write_json(summary, result)
    if result["status"] == "running":
        result.update(status=failure_status(log_path), error=f"evaluation exited {code}; see {log_path}",
                      finished_at=now(), wall_s=wall_s)
        evaluator.summarize_progress(result, directory)
        evaluator._write_json(summary, result)
    if "planned_query_set_sha256" in result:
        cohort = result["planned_query_set_sha256"]
        if ((result["split_target_start_t"], result["split_target_end_t"]) != WINDOWS[job["dataset"]]
                or result["split"] != "validation"
                or result["metrics_protocol"] != evaluator.METRICS_PROTOCOL
                or result["checkpoint"] != job["checkpoint"]
                or cohorts.setdefault(job["dataset"], cohort) != cohort):
            raise ValueError("validation checkpoint, window, or shared query cohort mismatch")
        job["planned_query_set_sha256"] = cohort
    for key in ("planned_queries", "completed_queries", "query_coverage",
                "planned_snapshot_updates", "completed_snapshot_updates", "snapshot_update_coverage"):
        job[key] = result.get(key)
    job.update(validation_metrics(result),
               peak_gpu_memory_mib=result["gpu_memory"]["peak_gpu_memory_mib"])
    if result["status"] in ("complete", "timed_out", "no_samples"):
        return result["status"], result.get("truncation_reason")
    if result["status"] == "interrupted":
        raise KeyboardInterrupt
    return failure_status(log_path), result.get("error", f"evaluation exited {code}; see {log_path}")


def load_state(output, server, reference_dir):
    status_path = output / "status.json"
    if not status_path.exists():
        return plan(server, reference_dir)
    state = json.loads(status_path.read_text())
    if state.get("grid_server") != server:
        raise ValueError(f"{status_path}: output directory belongs to a different sweep")
    if server:
        expected = plan(server, reference_dir)
        keys = ("dataset", "m", "k_s", "slices_dir", "split_config")
        if ([tuple(j[k] for k in keys) for j in state["jobs"]]
                != [tuple(j[k] for k in keys) for j in expected["jobs"]]
                or state["reference_query_sets"] != expected["reference_query_sets"]):
            raise ValueError(f"{status_path}: existing queue or reference queries do not match")
    return state


def run(output, lock, *, server=None, reference_dir=None):
    import torch

    torch.set_num_threads(2)
    state = load_state(output, server, reference_dir)
    pending = any(job["status"] in ("queued", "running") for job in state["jobs"])
    with keep_driver(env=ENV, enabled=pending):
        return _run_jobs(output, lock, server, state)


def _run_jobs(output, lock, server, state):
    state.pop("finished_at", None)
    state.update(status="running", driver_pid=os.getpid())
    cohorts = dict(state.get("reference_query_sets", {}))
    if not server:
        cohorts.update((job["dataset"], job["planned_query_set_sha256"]) for job in state["jobs"]
                       if "planned_query_set_sha256" in job)
    save(output, state)
    try:
        for job in state["jobs"]:
            if job["status"] not in ("queued", "running"):
                continue
            label = f"{job['dataset']}/m{job['m']}_ks{job['k_s']}"
            folder = output / label
            job.update(status="running", error=None)
            stage = "train_status"
            try:
                if job[stage] not in ("complete", "reused"):
                    directory = next_attempt(folder, "train")
                    job.update(train_status="running", training_dir=str(directory))
                    save(output, state)
                    print(f"{now()} {label} training")
                    job[stage], job["error"] = train(job, directory, lock)
                    save(output, state)
                stage = "evaluation_status"
                if job["train_status"] in ("complete", "reused"):
                    directory = next_attempt(folder, "eval")
                    job.update(evaluation_status="running", evaluation_dir=str(directory))
                    save(output, state)
                    print(f"{now()} {label} validation")
                    job[stage], job["error"] = evaluate(job, directory, cohorts, lock)
                    job["status"] = job[stage]
                else:
                    job.update(evaluation_status="skipped_training", status=job["train_status"])
            except Exception as error:
                traceback.print_exc()
                job.update({stage: "failed", "status": "failed", "error": str(error)})
            save(output, state)
            print(f"{now()} {label} {job['status']}")
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        save(output, state)
        return 130
    state.update(status="complete" if all(job["status"] == "complete" for job in state["jobs"])
                 else "finished_with_incomplete_jobs", finished_at=now())
    save(output, state)
    print(f"{now()} {state['status']}: {output / 'results.csv'}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--server", choices=GRID_SERVERS,
                        help="run only the 22 missing grid configurations assigned to A or B")
    parser.add_argument("--reference-dir", type=Path,
                        help="original sweep root containing the assigned datasets' default query plans")
    args = parser.parse_args()
    if (args.server is None) != (args.reference_dir is None):
        parser.error("--server and --reference-dir must be used together")
    os.environ.update(ENV)
    if args.dry_run:
        print(json.dumps(plan(args.server, args.reference_dir), indent=2))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required unless --dry-run is set")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    with (output / "driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(output, lock, server=args.server, reference_dir=args.reference_dir)


if __name__ == "__main__":
    sys.exit(main())
