#!/usr/bin/env python3
"""Run selected snapshot baseline trainings sequentially on one GPU."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback


ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "third_party"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.baseline_split import CURRENT_SPLIT, training_boundaries
from datasets.dataset_names import FORMAL_WINDOWS
from methods.baseline_names import AUTHOR_MODELS, FORMAL
from scripts.cuda_startup import initialize_worker, keep_driver, training_command
from scripts.training_timeout import TRAINING_TIMEOUT_SECONDS, wait_for_training

DATASETS = {name: (name, window) for name, window in FORMAL_WINDOWS.items()}
# Keep historical data addressable for explicit checkpoint inspection.
DATASETS["mooc"] = ("mooc", "step_43200_window_86400")
FORMAL_DATASETS = tuple(FORMAL_WINDOWS)
DEFAULT_DATASETS = ("Email", "Reddit", "LastFM", "Wiki-Talk")
METHODS = FORMAL
MIN_FREE_BYTES = 4 * 1024 ** 3


def _write_json(path, payload):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=str(path.parent), delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _update(path, **fields):
    payload = json.loads(Path(path).read_text())
    payload.update(fields, updated_at=datetime.now(timezone.utc).isoformat())
    _write_json(path, payload)
    return payload


def _run(command, cwd, *, env=None):
    command = training_command(command)
    print("command:", json.dumps(command), flush=True)
    subprocess.run(command, cwd=str(cwd), env=env, check=True)


def _train(job, job_path):
    method, dataset = job["method"], job["dataset"]
    if job["split_rule"] != CURRENT_SPLIT:
        raise ValueError("training requires the current 70/15/15 split")
    slices = Path(job["slices_dir"])
    batch = Path(job["batch_dir"])
    output = batch / "artifacts" / method / dataset
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               NUMBA_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               PYTHONUNBUFFERED="1")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")

    epochs = 1 if job.get("smoke") else 50
    if method == "EAGLE":
        from training.baselines.eagle_hybrid import prepare_run

        run, metadata = prepare_run(dataset, slices, BASELINES / "EAGLE", output.parent, epochs)
        _update(job_path, artifact=str(run), checkpoint=metadata["checkpoint"])
        _run(metadata["command"], run, env=env)
        if not Path(metadata["checkpoint"]).is_file():
            raise FileNotFoundError("EAGLE did not produce its trained checkpoint")
    elif method == "Zebra":
        _run([sys.executable, "-u", "-m", "training.baselines.zebra", slices,
              "--dataset", dataset, "--output-dir", output, "--epochs", epochs], ROOT, env=env)
        from methods.zebra import verify_checkpoint
        checkpoint = output / "best.pt"
        info = verify_checkpoint(checkpoint, slices, dataset, job["snapshot_count"])
        _update(job_path, artifact=str(output), checkpoint=str(checkpoint),
                best_epoch=info["best_epoch"])
    elif method in AUTHOR_MODELS:
        _run([sys.executable, "-u", "-m", "training.baselines.temporal_links",
              method, slices, "--output-dir", output,
              "--dataset", dataset, "--epochs", epochs],
             ROOT, env=env)
        if not (output / "best.pt").is_file():
            raise FileNotFoundError(method + " did not produce its trained checkpoint")
        _update(job_path, artifact=str(output), checkpoint=str(output / "best.pt"))
    elif method == "TFWave":
        _run([sys.executable, "-u", "-m", "training.baselines.tfwaveformer", slices,
              "--output-dir", output, "--device", "cuda:0", "--epochs", "30",
              "--patience", "5", "--threads", "2"], ROOT, env=env)
        if not (output / "best.pt").is_file():
            raise FileNotFoundError("TFWave did not produce its trained checkpoint")
        _update(job_path, artifact=str(output), checkpoint=str(output / "best.pt"))
    else:
        raise ValueError("unknown method: " + method)


def worker(job_path):
    job_path = Path(job_path).resolve()
    job = json.loads(job_path.read_text())
    batch = Path(job["batch_dir"])
    try:
        free = shutil.disk_usage(batch).free
        if free < MIN_FREE_BYTES:
            raise RuntimeError("insufficient disk space: {} bytes free".format(free))
        _update(job_path, status="running", pid=os.getpid(), pgid=os.getpgrp(),
                started_at=job.get("started_at", datetime.now(timezone.utc).isoformat()))
        print("running on cuda:0: {} {} ({} bytes free)".format(
            job["method"], job["dataset"], free), flush=True)
        _train(job, job_path)
        _update(job_path, status="complete", finished_at=datetime.now(timezone.utc).isoformat())
        print("complete: {} {}".format(job["method"], job["dataset"]), flush=True)
    except BaseException as error:
        traceback.print_exc()
        _update(job_path, status="failed", error="{}: {}".format(
            type(error).__name__, error), finished_at=datetime.now(timezone.utc).isoformat())
        raise


def run_batch(batch):
    batch = Path(batch).resolve()
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with (batch / "supervisor.lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = batch / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["status"] != "scheduled":
            raise RuntimeError("batch already started: {}".format(batch))
        pending = any(json.loads(Path(p).read_text())["status"] == "scheduled" for p in manifest["jobs"])
        stack.enter_context(keep_driver(env=env, enabled=pending))
        manifest = _update(manifest_path, status="running", supervisor_pid=os.getpid())
        for path in manifest["jobs"]:
            job = json.loads(Path(path).read_text())
            if job["status"] != "scheduled":
                continue
            started = datetime.now(timezone.utc)
            _update(path, started_at=started.isoformat(),
                    timeout_seconds=TRAINING_TIMEOUT_SECONDS,
                    deadline_at=(started + timedelta(seconds=TRAINING_TIMEOUT_SECONDS)).isoformat())
            with Path(job["log"]).open("ab", buffering=0) as log:
                process = subprocess.Popen(
                    [sys.executable, "-u", __file__, "worker", str(path)],
                    cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
                try:
                    code = wait_for_training(process)
                except subprocess.TimeoutExpired:
                    _update(path, status="timed_out",
                            error="training exceeded {} seconds".format(TRAINING_TIMEOUT_SECONDS),
                            returncode=process.returncode,
                            finished_at=datetime.now(timezone.utc).isoformat())
                    print("{} {}: timed_out".format(job["method"], job["dataset"]), flush=True)
                    continue
            if code and json.loads(Path(path).read_text())["status"] != "failed":
                _update(path, status="failed", error="worker exited {}".format(
                    code), finished_at=datetime.now(timezone.utc).isoformat())
            print("{} {}: {}".format(job["method"], job["dataset"], code), flush=True)
        jobs = [json.loads(Path(path).read_text()) for path in manifest["jobs"]]
        _update(manifest_path, status="complete" if all(
            job["status"] == "complete" for job in jobs) else "finished_with_failures",
            finished_at=datetime.now(timezone.utc).isoformat())


def _select(requested, available, label):
    selected = tuple(requested) if requested else tuple(available)
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError("unknown {}: {}".format(label, ", ".join(unknown)))
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate {} selection".format(label))
    return selected


def launch(dataset_names=None, method_names=None, *, start=True, jobs=None, smoke=False):
    from datasets.baseline_eval import load_test_samples
    from datasets.dataset_builder import load_time_slice_manifest
    if start:
        initialize_worker("cuda:0", restart=__name__ == "__main__")

    dataset_names = _select(dataset_names, FORMAL_DATASETS, "dataset")
    method_names = _select(METHODS if method_names is None else method_names,
                           METHODS, "method")
    if smoke and "TFWave" in method_names:
        raise ValueError("smoke does not support TFWave")
    if jobs is not None:
        jobs = tuple(jobs)
        if not jobs or len(set(jobs)) != len(jobs):
            raise ValueError("jobs must be non-empty and distinct")
        if any(dataset not in dataset_names or method not in method_names
               for dataset, method in jobs):
            raise ValueError("jobs must use selected datasets and methods")
        jobs = set(jobs)
    counts = {}
    for name in dataset_names:
        source_name, configuration = DATASETS[name]
        slices = ROOT / "data" / source_name / "time_slices" / configuration
        manifest = load_time_slice_manifest(slices)
        count = len(manifest["slices"])
        _, fit_end = training_boundaries(count)
        load_test_samples(slices, count)
        counts[name] = (slices, count, fit_end)
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    label = "baseline_smoke_" if smoke else "baseline_70_15_15_"
    batch = Path(tempfile.mkdtemp(prefix=label +
                   datetime.now().strftime("%Y%m%d_%H%M%S") + "_", dir=results))
    (batch / "jobs").mkdir()
    (batch / "logs").mkdir()
    job_paths = []
    for method in method_names:
        for dataset, (slices, count, test_start) in counts.items():
            if jobs is not None and (dataset, method) not in jobs:
                continue
            name = "{}__{}".format(method, dataset)
            path = batch / "jobs" / (name + ".json")
            log = batch / "logs" / (name + ".log")
            _write_json(path, dict(method=method, dataset=dataset,
                        display_name=method, dataset_display_name=dataset,
                        snapshot_count=count, test_start_t=test_start,
                        slices_dir=str(slices), batch_dir=str(batch),
                        log=str(log), split_rule=CURRENT_SPLIT, status="scheduled", smoke=smoke,
                        timeout_seconds=TRAINING_TIMEOUT_SECONDS))
            job_paths.append(path)
    manifest_path = batch / "manifest.json"
    _write_json(manifest_path, dict(protocol=CURRENT_SPLIT,
                datasets=list(dataset_names), methods=list(method_names),
                jobs=[str(job) for job in job_paths], status="scheduled",
                created_at=datetime.now(timezone.utc).isoformat()))
    if start:
        with (batch / "supervisor.log").open("ab", buffering=0) as log:
            process = subprocess.Popen(["nohup", sys.executable, "-u", __file__,
                                        "run-batch", str(batch)], cwd=ROOT,
                                       stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        print("{} pid={}".format(batch, process.pid), flush=True)
    return batch


def status(batch):
    batch = Path(batch)
    manifest = json.loads((batch / "manifest.json").read_text())
    for path in manifest["jobs"]:
        job = json.loads(Path(path).read_text())
        name = job["method"]
        dataset = job["dataset"]
        if job.get("reused_checkpoint") and job["status"] == "complete":
            print("reused {:21} {:17} source_status={} {}".format(
                name, dataset, job["source_status"], job["reused_checkpoint"]))
            continue
        print("{} {:21} {:17} pid={} {}".format(
            job["status"], name, dataset, job.get("pid", "-"),
            job.get("error", job.get("checkpoint", ""))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch_parser = sub.add_parser("launch")
    launch_parser.add_argument("--datasets", nargs="+", choices=sorted(FORMAL_DATASETS),
                               default=list(DEFAULT_DATASETS))
    launch_parser.add_argument("--smoke", action="store_true", help="isolated one-epoch run")
    launch_parser.add_argument("--methods", nargs="+", choices=sorted(METHODS),
                               default=list(METHODS))
    launch_parser.add_argument("--job", action="append", metavar="DATASET:METHOD",
                               help="Run only selected dataset/method pairs; repeat as needed")
    sub.add_parser("run-batch").add_argument("batch")
    sub.add_parser("worker").add_argument("job")
    sub.add_parser("status").add_argument("batch")
    args = parser.parse_args()
    if args.command == "launch":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if args.job:
            pairs = []
            for value in args.job:
                dataset, separator, method = value.partition(":")
                if not separator or not dataset or not method or ":" in method:
                    parser.error("--job must be DATASET:METHOD")
                pair = dataset, method
                if pair[0] not in FORMAL_DATASETS or pair[1] not in METHODS:
                    parser.error("unknown dataset or method in --job: " + value)
                if pair in pairs:
                    parser.error("duplicate --job: " + value)
                pairs.append(pair)
            launch(list(dict.fromkeys(dataset for dataset, _ in pairs)),
                   list(dict.fromkeys(method for _, method in pairs)), jobs=pairs, smoke=args.smoke)
        else:
            launch(args.datasets, args.methods, smoke=args.smoke)
    elif args.command == "run-batch":
        run_batch(args.batch)
    elif args.command == "worker":
        worker(args.job)
    else:
        status(args.batch)


if __name__ == "__main__":
    main()
