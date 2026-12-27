"""Run validation jobs on two slots sharing one GPU, with a single wall-clock budget."""
import argparse
from collections import Counter, deque
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts import baseline_calibration as cal
from scripts.cuda_startup import INIT_FAILED, initialize_worker, keep_driver, retry_delay
from scripts.evaluate_communities import ROOT, FORMAL_DATASETS, FORMAL, _write_json, resolve_spec
from scripts.fast_calibration import score_job

CATALOG = ROOT / "models"
PRIORITY = [("Coin", "EAGLE"), ("Wiki-Talk", "Zebra"),
            ("Coin", "Zebra"), ("Wiki-Talk", "EAGLE")]
FIELDS = ["dataset", "method", "status", "slot", "elapsed_s", "threshold", "lambda",
          "validation_f1", "check_f1", "balanced_f1", "review_flags", "log"]
COMPARISON = ["previous_threshold", "previous_lambda", "previous_check_f1",
              "previous_unlinked_fp", "check_unlinked_fp"]


def now():
    return datetime.now(timezone.utc).isoformat()


def review_sources(source):
    """Freeze the subset from an installed run. Refuse stale flags or replaced records."""
    summary = json.loads((source / "summary.json").read_text())
    if (summary["status"] != "complete" or not summary["installed"]
            or summary["protocol"] != cal.FAST_PROTOCOL):
        raise ValueError("review requires a completed and installed fast calibration")
    selected = {}
    seen = set()
    for job in summary["jobs"]:
        pair = job["dataset"], job["method"]
        if pair in seen or job["status"] != "complete":
            raise ValueError("duplicate or incomplete source job")
        seen.add(pair)
        spec = resolve_spec(*pair)
        record = cal.read_calibration(spec)
        digest = cal.file_hash(source / pair[0] / pair[1] / "calibration.json")
        if (record["protocol"] != cal.FAST_PROTOCOL or record["review_flags"] != job["review_flags"]
                or digest != cal.file_hash(cal.calibration_path(spec))):
            raise ValueError(f"source results differ from installed calibration for {pair}")
        if record["review_flags"]:
            selected[pair] = digest
    if not selected:
        raise ValueError("no flagged calibrations in source run")
    return selected


def plan_jobs(review_from=None):
    selection = review_sources(review_from) if review_from else None
    protocol = cal.REVIEW_PROTOCOL if selection is not None else cal.FAST_PROTOCOL
    jobs = []
    for dataset in FORMAL_DATASETS:
        for method in FORMAL:
            if selection is not None and (dataset, method) not in selection:
                continue
            spec = resolve_spec(dataset, method)
            if not spec["checkpoint"]:
                continue
            if Path(spec["checkpoint"]).parent != CATALOG / dataset / method:
                raise ValueError("unexpected model source")
            plan = cal.binding(spec, protocol)
            jobs.append(dict(dataset=dataset, method=method, targets=plan["targets"],
                             stratum_limits=plan["stratum_limits"], status="queued",
                             log=f"logs/{dataset}__{method}.log", attempts=0))
            if selection is not None:
                jobs[-1]["previous_sha256"] = selection[dataset, method]
    if selection is not None and len(jobs) != len(selection):
        raise ValueError("cannot resolve every flagged checkpoint")

    def key(job):
        pair = job["dataset"], job["method"]
        if pair in PRIORITY:
            return (0, PRIORITY.index(pair))
        # Start longer replays first, allowing each free slot to take the next job.
        order = ["Sup-User", "LastFM", "Ask-Ub", "Reddit", "Email"]
        return (1 if pair[1] in ("EAGLE", "Zebra") else 2,
                order.index(pair[0]) if pair[0] in order else len(order))

    return sorted(jobs, key=key)


def csv_bytes(rows, fields):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def replace(path, data):
    temporary = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def save(run, state):
    state["counts"] = dict(Counter(j["status"] for j in state["jobs"]))
    state["updated_at"] = now()
    fields = FIELDS + COMPARISON if state["protocol"] == cal.REVIEW_PROTOCOL else FIELDS
    replace(run / "thresholds.csv", csv_bytes(state["jobs"], fields))
    _write_json(run / "summary.json", state)


def backup(run):
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=CATALOG, check=True)
    for path in [CATALOG / "index.csv", CATALOG / "SHA256SUMS", *CATALOG.glob("*/*/calibration.json")]:
        target = run / "previous" / path.relative_to(CATALOG)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def publish(run, jobs, protocol=cal.FAST_PROTOCOL):
    """Install only a complete batch. Replace files rather than writing through hard links."""
    previous = run / "previous"
    sums = previous / "SHA256SUMS"
    index = previous / "index.csv"
    hashes = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split("  ", 1)
        hashes[name] = digest
    with index.open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    by_key = {(r["dataset"], r["method"]): r for r in rows}
    staged = {}
    for job in jobs:
        dataset, method = job["dataset"], job["method"]
        path = Path(dataset) / method / "calibration.json"
        record = json.loads((run / path).read_text())
        expected = cal.binding(resolve_spec(dataset, method), protocol)
        if protocol == cal.REVIEW_PROTOCOL:
            prior = previous / path
            if (not json.loads(prior.read_text())["review_flags"]
                    or cal.file_hash(prior) != job["previous_sha256"]
                    or record["previous_sha256"] != job["previous_sha256"]):
                raise ValueError("refusing to replace a changed or unflagged calibration")
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError("model or sample plan changed before installation")
        if by_key[dataset, method]["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("catalog weight mismatch")
        by_key[dataset, method]["calibration"] = str(Path("models") / path)
        staged[path] = (run / path).read_bytes()
    if protocol == cal.FAST_PROTOCOL:
        staged[Path("index.csv")] = csv_bytes(rows, reader.fieldnames)
    import hashlib
    for path, data in staged.items():
        hashes[str(path)] = hashlib.sha256(data).hexdigest()
    staged[Path("SHA256SUMS")] = "".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode()
    for path in staged:
        old, current = previous / path, CATALOG / path
        if current.exists() != old.exists() or (old.exists() and old.read_bytes() != current.read_bytes()):
            raise ValueError("catalog changed during run: " + str(path))
    installed = []
    try:
        for path, data in staged.items():
            replace(CATALOG / path, data)
            installed.append(path)
        for job in jobs:
            cal.read_calibration(resolve_spec(job["dataset"], job["method"]))
        subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=CATALOG, check=True)
    except BaseException:
        for path in reversed(installed):
            if (previous / path).exists():
                replace(CATALOG / path, (previous / path).read_bytes())
            else:
                (CATALOG / path).unlink()
        raise


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def dispatch(run, state, deadline):
    pending, active = deque(state["jobs"]), {}
    ready_at = {}
    fields = FIELDS[5:-1] + (COMPARISON if state["protocol"] == cal.REVIEW_PROTOCOL else [])
    try:
        while active or pending:
            if time.monotonic() >= deadline:
                for job in pending:
                    job.update(status="not_started_budget")
                for process, job, started in active.values():
                    stop(process)
                    job.update(status="timed_out", elapsed_s=round(time.monotonic() - started, 2))
                break
            for slot in range(1, state["slots"] + 1):
                if slot in active:
                    process, job, started = active[slot]
                    code = process.poll()
                    if code is None:
                        continue
                    del active[slot]
                    job.update(returncode=code, finished_at=now(), elapsed_s=round(time.monotonic()-started, 2))
                    path = run / job["dataset"] / job["method"] / "calibration.json"
                    if code == 0 and path.exists():
                        record = json.loads(path.read_text())
                        job.update(status="complete", **{k: record[k] for k in fields})
                    elif code == INIT_FAILED:
                        delay = retry_delay(job["attempts"] - 1, deadline)
                        job.setdefault("cuda_init_failures", []).append(
                            dict(pid=job["pid"], time=now(), retry_delay_s=delay))
                        if delay is None:
                            job.update(status="failed", error="CUDA initialization error 3")
                        else:
                            job.update(status="retry_queued")
                            ready_at[job["log"]] = time.monotonic() + delay
                            pending.append(job)
                            print(now(), job["log"], "CUDA startup retry in", delay, "s", flush=True)
                    else:
                        job.update(status="failed")
                    print(now(), slot, job["dataset"], job["method"], job["status"], job["elapsed_s"], flush=True)
                    save(run, state)
                if pending:
                    current = time.monotonic()
                    if current >= deadline:
                        break
                    job = next((j for j in pending if ready_at.get(j["log"], 0) <= current), None)
                    if job is None:
                        continue
                    pending.remove(job)
                    ready_at.pop(job["log"], None)
                    cmd = [sys.executable, "-B", "-u", "-m", "scripts.run_fast_calibration",
                           "--output-dir", str(run), "--job", job["dataset"], job["method"]]
                    if state["protocol"] == cal.REVIEW_PROTOCOL:
                        cmd.extend(["--previous-sha256", job["previous_sha256"]])
                    with (run / job["log"]).open("ab", buffering=0) as stream:
                        process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                    job.update(slot=slot, status="running", started_at=now(), pid=process.pid,
                               attempts=job["attempts"]+1)
                    active[slot] = process, job, time.monotonic()
                    print(now(), slot, job["dataset"], job["method"], "started", process.pid, flush=True)
                    save(run, state)
            if active or pending:
                time.sleep(max(0, min(1, deadline - time.monotonic())))
    finally:
        for process, _, _ in active.values():
            stop(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--job", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--previous-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--review-from", type=Path, help="only recalibrate flagged jobs of this installed run")
    parser.add_argument("--expect-jobs", type=int, help="reject an unexpected job count before starting")
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--install", action="store_true", help="back up and replace catalog calibrations after success")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = args.output_dir.resolve()
    if args.job:
        initialize_worker("cuda:0", queued=True)
        protocol = cal.REVIEW_PROTOCOL if args.previous_sha256 else cal.FAST_PROTOCOL
        score_job(run, *args.job, protocol, args.previous_sha256)
        return
    if args.slots < 1 or args.timeout_seconds < 1:
        parser.error("slots and budget must be positive")
    started = time.monotonic()
    protocol = cal.REVIEW_PROTOCOL if args.review_from else cal.FAST_PROTOCOL
    state = dict(protocol=protocol, pid=os.getpid(), started_at=now(), timeout_s=args.timeout_seconds,
                 slots=args.slots, install=args.install, installed=False, status="planning",
                 jobs=plan_jobs(args.review_from))
    if args.review_from:
        state["review_from"] = str(args.review_from.resolve())
    expected = args.expect_jobs if args.review_from else 25
    if expected is not None and len(state["jobs"]) != expected:
        raise ValueError(f"expected {expected} jobs, found {len(state['jobs'])}")
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return
    (run / "logs").mkdir(parents=True, exist_ok=False)
    save(run, state)
    try:
        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        if not gpu.isdigit():
            raise ValueError("single numeric GPU ID required")
        uuid = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=uuid",
                                        "--format=csv,noheader"], text=True).strip()
        os.environ["CALIBRATION_GPU_UUID"] = uuid.removeprefix("GPU-")
        state.update(gpu=gpu, gpu_uuid=uuid)
        if args.install:
            backup(run)
        state.update(status="running")
        deadline = started + args.timeout_seconds
        with keep_driver(deadline=deadline, enabled=bool(state["jobs"])):
            dispatch(run, state, deadline)
        if all(j["status"] == "complete" for j in state["jobs"]):
            if args.install:
                publish(run, state["jobs"], protocol)
                state["installed"] = True
            state.update(status="complete")
        else:
            state.update(status="incomplete")
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        state.update(finished_at=now(), wall_s=round(time.monotonic() - started, 2))
        save(run, state)
        print(now(), state["status"], state["counts"], "installed", state["installed"], flush=True)
    return int(state["status"] != "complete")


if __name__ == "__main__":
    sys.exit(main())
