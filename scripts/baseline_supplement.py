"""Launch from the project root with python -m scripts.baseline_supplement RUN_DIR."""
import argparse
from collections import Counter, deque
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

import psutil
import pynvml as nv

from datasets.baseline_split import CURRENT_SPLIT, training_boundaries
from scripts.baseline_training_batch import ROOT, _write_json
from scripts.cuda_startup import INIT_FAILED, keep_driver, retry_delay, training_command
from scripts.supplement_models import finalize, install, read, restore_wiki
from scripts.training_timeout import stop_training_process
from training.baselines.stopping import DELTA, PATIENCE, PROGRESS_ENV

BUDGET = 48 * 3600
MIB = 2**20
# Priority, dataset, method, reserved GPU and anonymous host memory (GiB).
PLAN = [
    (0, "Wiki-Talk", "TFWave", 0, 0),
    (1, "Stack", "EAGLE", 3, 72),
    (1, "LastFM", "TFWave", 4, 6),
    (1, "Wiki-Talk", "GMixer", 6, 10),
    (1, "Ask-Ub", "TFWave", 4, 6),
    (1, "Reddit", "TGN", 4, 4),
    (1, "LastFM", "DyG", 5, 6),
    (2, "Ask-Ub", "DyG", 4, 7),
    (2, "Sup-User", "TFWave", 4, 7),
    (2, "Stack", "Zebra", 20, 30),
    (2, "Wiki-Talk", "DyG", 5, 12),
    (2, "Sup-User", "DyG", 5, 8),
    (3, "Ask-Ub", "TGN", 6, 7),
    (3, "Sup-User", "TGN", 6, 9),
    (4, "Wiki-Talk", "TGN", 8, 14),
    (4, "Stack", "DyG", 7, 52),
    (4, "Stack", "GMixer", 13, 48),
    (4, "Stack", "TGN", 16, 52),
    (4, "Stack", "TFWave", 6, 36),
]


def stamp(t=None):
    return datetime.fromtimestamp(t if t is not None else time.time(), timezone.utc).isoformat()


def make_jobs(batch):
    with (ROOT / "models/index.csv").open() as stream:
        index = {(r["dataset"], r["method"]): r for r in csv.DictReader(stream)}
    jobs = []
    for number, (priority, dataset, method, gpu, host) in enumerate(PLAN, 1):
        row = index[dataset, method]
        if row["status"] == "complete" and (ROOT / row["checkpoint"]).is_file():
            continue
        if row["checkpoint"] or (ROOT / "models" / dataset / method).exists():
            raise ValueError(f"inspect existing model before retraining {dataset}/{method}")
        slices = ROOT / row["slices_dir"]
        manifest = read(slices / "metadata.json")
        if manifest["dataset"] != dataset:
            raise ValueError("wrong slice manifest")
        count = manifest["slice_count"]
        name = method + "__" + dataset
        metric = "ap" if method in ("TFWave", "EAGLE", "Zebra") else "loss"
        j = dict(number=number, priority=priority, dataset=dataset, method=method, name=name,
                 status="queued", attempts=0, batch_dir=str(batch),
                 slices_dir=str(slices), snapshot_count=count, split_rule=CURRENT_SPLIT,
                 test_start_t=training_boundaries(count)[1], timeout_seconds=BUDGET,
                 epochs=30 if method == "TFWave" else 50,
                 job_path=str(batch / "jobs" / (name + ".json")),
                 log=str(batch / "logs" / (name + ".log")),
                 progress=str(batch / "progress" / (name + ".json")),
                 host_mib=host*1024, gpu_mib=gpu*1024, exclusive=method == "Zebra")
        if priority:
            j.update(patience=PATIENCE, metric=metric, delta=DELTA[metric])
        else:
            j["source_record"] = row["source_record"]
        jobs.append(j)
    return jobs


def command(job):
    ds, method = job["dataset"], job["method"]
    slices = job["slices_dir"]
    out = Path(job["batch_dir"]) / "artifacts" / method / ds
    args = [slices, "--output-dir", out, "--epochs", job["epochs"]]
    if method == "EAGLE":
        module, args = "eagle_hybrid", [ds, slices, out.parent]
    elif method == "TFWave":
        module = "tfwaveformer"
        args += ["--device", "cuda:0", "--patience", PATIENCE, "--threads", 2]
    elif method == "Zebra":
        module = "zebra"
        args += ["--dataset", ds]
    else:
        module = "temporal_links"
        args = [method, *args, "--dataset", ds, "--device", "cuda:0"]
    return training_command([sys.executable, "-m", "training.baselines." + module, *args],
                            queued=True)


def resources(running, history):
    cards = {}
    for gpu in (0, 1):
        handle = nv.nvmlDeviceGetHandleByIndex(gpu)
        uuid = nv.nvmlDeviceGetUUID(handle)
        used = {p.pid: p.usedGpuMemory // MIB for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)}
        free = nv.nvmlDeviceGetMemoryInfo(handle).free // MIB
        util = nv.nvmlDeviceGetUtilizationRates(handle).gpu
        history[gpu].append(util)
        owned = {j["pid"] for j in running if j["gpu"] == gpu and j["gpu_uuid"] == uuid}
        cards[gpu] = dict(uuid=uuid, free=free, used=used, util=util,
                          external=sorted(used.keys()-owned),
                          busy=len(history[gpu]) >= 30 and sum(history[gpu])/len(history[gpu]) >= 92)
    return dict(cards=cards, available=psutil.virtual_memory().available // MIB,
                disk=shutil.disk_usage(ROOT).free // MIB)


def choose(queue, running, stats, limit, now):
    """Reserve unseen peaks, including jobs just admitted on this same tick."""
    host = stats["available"] - sum(max(0, j["host_mib"]-j.get("anon_mib", 0)) for j in running)
    for j in queue:
        if now < j.get("ready", 0) or host < j["host_mib"] + 8192:
            continue
        if stats["disk"] < (80 if j["method"] == "EAGLE" else 15)*1024:
            continue
        choices = []
        for gpu, card in stats["cards"].items():
            current = [r for r in running if r["gpu"] == gpu]
            if card["external"] or len(current) >= limit or any(r["exclusive"] for r in current):
                continue
            if current and (j["exclusive"] or card["busy"] or
                            any(r["deadline"]-now < 3600 for r in current)):
                continue
            room = card["free"] - sum(max(0, r["gpu_mib"]-card["used"].get(r["pid"], 0))
                                      for r in current)
            if room >= j["gpu_mib"] + 2048:
                choices.append((len(current), card["util"], -room, gpu))
        if choices:
            return j, min(choices)[-1]
    return None


def launch(j, gpu, uuid):
    now = time.monotonic()
    if not j["attempts"]:
        t = time.time()
        j.update(started_at=stamp(t), deadline_at=stamp(t+BUDGET), deadline=now+BUDGET,
                 start=now, peak_gpu_mib=0, peak_rss_mib=0)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", NUMBA_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
               **{PROGRESS_ENV: j["progress"]})
    cmd = command(j)
    with open(j["log"], "a") as log:
        print(stamp(), "GPU", gpu, uuid, cmd, file=log, flush=True)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    j.update(gpu=gpu, gpu_uuid=uuid, pid=proc.pid, status="running", attempts=j["attempts"]+1)
    print(stamp(), j["name"], "GPU", gpu, "pid", proc.pid, flush=True)
    return proc


def sample(j, stats, now):
    used = stats["cards"].get(j["gpu"], {}).get("used", {}).get(j["pid"], 0)
    try:
        mem = Path(f'/proc/{j["pid"]}/status').read_text().splitlines()
        kb = {s.split(":")[0]: int(s.split()[1]) for s in mem if s.startswith(("VmRSS:", "RssAnon:"))}
    except OSError:
        kb = {}
    j.update(anon_mib=kb.get("RssAnon", 0)//1024, gpu_used_mib=used,
             peak_gpu_mib=max(j["peak_gpu_mib"], used),
             peak_rss_mib=max(j["peak_rss_mib"], kb.get("VmRSS", 0)//1024),
             elapsed_s=round(now-j["start"]), remaining_s=max(0, int(j["deadline"]-now)))
    progress = Path(j["progress"])
    if progress.exists():
        j.update(read(progress))
        j["estimated_more_epochs"] = min(j["epochs"]-j["completed_epochs"],
                                         int(j["remaining_s"]/max(0.001, j["mean_epoch_s"])))


def complete(j, code, timed_out, now):
    j.update(returncode=code, elapsed_s=round(now-j["start"]))
    if timed_out:
        j["remaining_s"] = 0
    if not timed_out and code == INIT_FAILED:
        delay = retry_delay(j["attempts"]-1, j["deadline"])
        if delay is not None:
            j.update(status="queued", ready=now+delay, anon_mib=0)
            print(stamp(), j["name"], "CUDA initialization retry in", delay, flush=True)
            return
    j["finished_at"] = stamp()
    if timed_out or code == 0:
        finalize(j, timed_out)
        if j["status"] == "complete":
            try:
                install(j)
            except Exception:
                j["install_error"] = traceback.format_exc()
                print(j["install_error"], flush=True)
    else:
        with open(j["log"], "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size-32768))
            tail = f.read().decode(errors="replace").lower()
        oom = "cuda out of memory" in tail or "cuda error: out of memory" in tail
        j.update(status="out_of_memory" if oom else "failed", error=tail[-1300:])
    print(stamp(), j["name"], j["status"], flush=True)


def report(batch, jobs, stats, state):
    for j in jobs:
        _write_json(j["job_path"], j)
    summary = dict(updated_at=stamp(), supervisor_pid=os.getpid(), status=state,
                   counts=dict(Counter(j["status"] for j in jobs)), resources=stats, jobs=jobs)
    _write_json(batch / "summary.json", summary)
    keys = ("number priority dataset method status gpu pid elapsed_s remaining_s completed_epochs "
            "epochs metric value best_epoch best stale mean_epoch_s estimated_more_epochs "
            "peak_gpu_mib peak_rss_mib checkpoint installed").split()
    with (batch / "progress.tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(jobs)
    (batch / "progress.tmp").replace(batch / "progress.csv")


def dispatch(batch, jobs, limit):
    queue = [j for j in jobs if j["priority"]]
    procs = {}
    history = {i: deque(maxlen=30) for i in (0, 1)}
    next_report = 0
    stats = {}
    try:
        while queue or procs:
            active = [j for j in jobs if j["name"] in procs]
            try:
                stats = resources(active, history)
            except (nv.NVMLError, OSError, TypeError) as exc:
                stats = dict(cards={}, available=0, disk=0, error=str(exc))
            now = time.monotonic()
            for j in active.copy():
                proc = procs[j["name"]]
                code = proc.poll()
                sample(j, stats, now)
                timed_out = code is None and now >= j["deadline"]
                if timed_out:
                    stop_training_process(proc)
                    code = proc.returncode
                if code is None:
                    continue
                del procs[j["name"]]
                active.remove(j)
                try:
                    complete(j, code, timed_out, now)
                except Exception:
                    j.update(status="failed", error=traceback.format_exc())
                    print(j["error"], flush=True)
                if j["status"] == "queued":
                    queue.append(j)
                next_report = 0
            now = time.monotonic()
            for j in queue.copy():
                if j.get("deadline", float("inf")) <= now:
                    queue.remove(j)
                    j.update(status="timed_out", elapsed_s=BUDGET, finished_at=stamp(),
                             error="CUDA retry deadline expired")
                    next_report = 0
            while choice := choose(queue, active, stats, limit, now):
                j, gpu = choice
                queue.remove(j)
                try:
                    procs[j["name"]] = launch(j, gpu, stats["cards"][gpu]["uuid"])
                    active.append(j)
                except OSError:
                    j.update(status="failed", error=traceback.format_exc())
                next_report = 0
            if now >= next_report:
                report(batch, jobs, stats, "running")
                next_report = now + 15
            if procs or queue:
                time.sleep(2)
    except BaseException:
        for j in jobs:
            if j["name"] in procs:
                stop_training_process(procs[j["name"]])
                j.update(status="interrupted", finished_at=stamp())
        report(batch, jobs, stats, "interrupted")
        raise
    ok = all(j.get("installed") for j in jobs)
    report(batch, jobs, stats, "complete" if ok else "finished_with_exceptions")
    print(stamp(), Counter(j["status"] for j in jobs), flush=True)


def terminate(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--per-gpu", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    batch = args.batch.resolve()
    if args.plan:
        for j in make_jobs(batch):
            print(j["number"], j["name"], command(j) if j["priority"] else "restore")
        return
    if batch.parent != ROOT / "results" or not batch.name.startswith("baseline_supplement_"):
        parser.error("use results/baseline_supplement_<unique run id>")
    signal.signal(signal.SIGTERM, terminate)
    with (ROOT / "results/.baseline_supplement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = make_jobs(batch)
        batch.mkdir(exist_ok=True)
        for sub in ("jobs", "logs", "artifacts", "previous", "progress"):
            (batch / sub).mkdir()
        for file in ("index.csv", "SHA256SUMS", "README.md"):
            shutil.copy2(ROOT / "models" / file, batch / "previous")
        _write_json(batch / "manifest.json", dict(created_at=stamp(), per_gpu=args.per_gpu,
                    timeout_seconds=BUDGET, patience=PATIENCE, delta=DELTA, jobs=jobs))
        report(batch, jobs, {}, "preparing")
        for j in jobs:
            if not j["priority"]:
                restore_wiki(j)
                install(j)
                print(stamp(), "verified and restored", j["installed"], flush=True)
        report(batch, jobs, {}, "starting")
        nv.nvmlInit()
        try:
            uuids = [nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(i)) for i in (0, 1)]
            with keep_driver(env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids)),
                             enabled=any(j["priority"] for j in jobs)):
                dispatch(batch, jobs, args.per_gpu)
        finally:
            nv.nvmlShutdown()


if __name__ == "__main__":
    main()
