"""Run the frozen Batch 2 community test from one persistent shared queue on GPUs 0 and 1."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from scripts import batch2_pool as pool, batch2_results as reports
from scripts import evaluate_communities as single, evaluate_communities_batch as batch
from scripts.baseline_calibration import file_hash
from scripts.cuda_startup import INIT_FAILED, RETRY_DELAYS, keep_driver
from scripts.evaluation_timeout import EVALUATION_TIMEOUT_SECONDS as BUDGET, FINALIZE_GRACE_SECONDS
from methods.edge_generation import DEFAULT_EDGE_STRATEGY, EDGE_STRATEGIES

ROOT = single.ROOT
BOOT_ID = Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def now():
    return datetime.now(timezone.utc).isoformat()


def plan(output, slots, stack_source=None, memory_source=None, *, edge_strategy=None):
    args = batch.build_parser().parse_args([])
    if memory_source is not None:
        from scripts import memory_supplement
        jobs = memory_supplement.plan_jobs(memory_source)
        args.datasets = list(dict.fromkeys(j["dataset"] for j in jobs))
        args.methods = list(dict.fromkeys(j["method"] for j in jobs))
    elif stack_source is None:
        jobs = reports.make_plan()
        for job in jobs:
            if job["method"] == "Ours":
                job["edge_strategy"] = edge_strategy or DEFAULT_EDGE_STRATEGY
    else:
        from scripts import stack_supplement
        slots = 1
        args.datasets, args.methods = ["Stack"], ["Ours"]
        args.timeout_seconds = stack_supplement.BUDGET
        jobs = [stack_supplement.plan_job(stack_source, args)]
    strategies = {j["edge_strategy"] for j in jobs if j["method"] == "Ours"}
    if len(strategies) > 1:
        raise ValueError("batch contains different Ours edge strategies")
    args.edge_strategy = next(iter(strategies), None)
    for position, j in enumerate(sorted(jobs, key=pool.priority)):
        j.update(position=position, **pool.resources(j))
        if output is not None:
            j.update(summary=str(output / j["dataset"] / j["method"] / "summary.json"),
                     log=str(output / "logs" / f"{j['dataset']}__{j['method']}.log"))
    state = batch._state(args, jobs)
    if stack_source is not None:
        state["stack_source"] = str(stack_source.resolve())
    if memory_source is not None:
        state["memory_source"] = str(memory_source.resolve())
        state["evaluation_options"]["gpu_sample_interval_s"] = jobs[0]["gpu_sample_interval_s"]
    state.update(output_dir=str(output) if output else None, slots_per_gpu=slots, boot_id=BOOT_ID,
                 events=[], phases=reports.phase_totals(jobs), poll_seconds=pool.POLL_S,
                 gpu_reserve_mib=pool.GPU_RESERVE_MIB, host_reserve_mib=pool.HOST_RESERVE_MIB)
    return state


def command_for(job, uuid, remaining):
    args = batch.build_parser().parse_args([])
    args.split = job["split"]
    if job.get("start_t") != job.get("split_input_start_t"):
        args.start_t = job.get("start_t")
    args.timeout_seconds = remaining
    cmd = batch.evaluation_command(args, job, Path(job["summary"]).parent)
    for name in ("t_ppr_alpha", "t_ppr_beta"):
        if name in job:
            cmd += ["--" + name.replace("_", "-"), str(job[name])]
    if "gpu_sample_interval_s" in job:
        cmd += ["--gpu-sample-interval-s", str(job["gpu_sample_interval_s"])]
    return cmd + ["--queued-gpu-uuid", uuid]


def is_worker(pid, command):
    """Never adopt or signal an unrelated process after supervisor restart or PID reuse."""
    try:
        proc = Path("/proc") / str(pid)
        if os.getpgid(pid) != pid or proc.stat().st_uid != os.getuid():
            return False
        # During execve Linux can briefly expose an empty argv for a live child.
        for _ in range(5):
            argv = (proc / "cmdline").read_bytes()
            if argv:
                return argv.split(b"\0")[:-1] == [os.fsencode(arg) for arg in command]
            if (proc / "stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                break
            time.sleep(.02)
        return False
    except OSError:
        return False


def find_worker(job):
    if job.get("pid"):
        return job["pid"] if is_worker(job["pid"], job["command"]) else None
    # Crash between saving the launch intent and persisting the child's PID.
    for path in Path("/proc").glob("[0-9]*"):
        if is_worker(int(path.name), job["command"]):
            return int(path.name)
    return None


def failure_kind(error):
    text = error.lower()
    if "out of memory" in text or "outofmemory" in text:
        return "cuda_oom" if "cuda" in text else "out_of_memory"
    if "device mismatch" in text or "invalid device ordinal" in text:
        return "device_mismatch"
    if "calibration" in text:
        return "calibration"
    if "initialization error 3" in text:
        return "cuda_initialization"
    return "evaluation"


def finalize(job, code, *, exceeded=False, error=None):
    """Read only stopped workers. Rebuild partial aggregates even after a hard kill."""
    path = Path(job["summary"])
    clock = time.monotonic()
    job.update(finished_at=now(), returncode=code, wall_s=clock - job.get("start_clock", clock))
    try:
        result = json.loads(path.read_text()) if path.exists() else {}
        if result.get("status") in ("complete", "no_samples", "timed_out"):
            status = result["status"]
            if code not in (0, None) and not exceeded:
                status = "failed"
        elif exceeded:
            status = "timed_out"
        else:
            status = "failed"
        if status == "failed":
            error = error or result.get("error") or f"worker exited {code}, last status {result.get('status')}"
            job.update(error=error, failure_kind=failure_kind(error))
            result.update(error=error)
        if status == "timed_out":
            job.update(error="whole evaluation time limit", failure_kind="timeout")
            result.update(truncated=True, truncation_reason="evaluation_time_limit")
            result.setdefault("timeout_enforced_by", "supervisor")
        directory = path.parent
        if (directory / "queries.jsonl").exists() or (directory / "snapshot_updates.jsonl").exists() or status in (
                "complete", "no_samples"):
            reports.validate_result(job, result)
        for key in ("dataset", "method", "checkpoint", "offline_training_s", "split",
                    "planned_queries", "planned_snapshot_updates", "planned_query_set_sha256"):
            result.setdefault(key, job[key])
        result.setdefault("metrics_protocol", single.METRICS_PROTOCOL)
        if job["method"] == "Ours":
            result.setdefault("edge_strategy", job.get("edge_strategy", DEFAULT_EDGE_STRATEGY))
        result.setdefault("finished_at", job["finished_at"])
        result.update(status=status, timeout_seconds=job.get("timeout_seconds", BUDGET),
                      supervisor_wall_s=job["wall_s"])
        single.summarize_progress(result, directory)
        directory.mkdir(parents=True, exist_ok=True)
        single._write_json(path, result)
        job.update(status=status, result=result)
    except Exception as exc:
        job.update(status="failed", error=f"{type(exc).__name__}: {exc}", failure_kind="result_validation")


class Scheduler:
    export_progress = staticmethod(reports.export_progress)
    export_final = staticmethod(reports.export_common)

    def __init__(self, output, state):
        self.output, self.state = output, state
        self.jobs = state["jobs"]
        self.processes = {}
        self.next_poll = 0
        self.last_blocked = None

    def running(self):
        return [j for j in self.jobs if j["status"] == "running"]

    def save(self):
        self.state.update(updated_at=now(), active_phase=pool.current_phase(self.jobs),
                          phases=reports.phase_totals(self.jobs))
        batch._save(self.output, self.state)

    def event(self, job):
        gpu = job.get("gpu")
        colocated = [j["pid"] for j in self.running() if j["gpu"] == gpu]
        event = dict(time=now(), dataset=job["dataset"], method=job["method"], gpu=gpu,
                     status=job["status"], pid=job.get("pid"), same_gpu_pids=colocated,
                     attempt=len(job["attempts"]))
        if "config_id" in job:
            event["config_id"] = job["config_id"]
        if job["status"] == "retry_wait":
            event["cuda_retry_delay_s"] = job["attempts"][-1]["retry_delay_s"]
        if job.get("error"):
            event["error"] = job["error"]
        self.state["events"].append(event)
        print(json.dumps(event), flush=True)
        self.save()
        self.export_progress(self.output, self.jobs)

    def start(self, job, gpu, uuid):
        # Refuse changes even if a new calibration would pass the evaluator's own binding.
        try:
            if "calibration" in job and file_hash(job["calibration"]) != job["calibration_sha256"]:
                raise ValueError("calibration changed after planning")
            if job["method"] == "Ours" and file_hash(job["checkpoint"]) != job["checkpoint_sha256"]:
                raise ValueError("checkpoint changed after planning")
        except (ValueError, OSError) as exc:
            finalize(job, None, error=str(exc))
            self.event(job)
            return
        clock = time.monotonic()
        if "start_clock" not in job:
            job.update(started_at=now(), start_clock=clock, deadline=clock + job.get("timeout_seconds", BUDGET))
        if clock >= job["deadline"]:
            finalize(job, None, exceeded=True)
            self.event(job)
            return
        cmd = command_for(job, uuid, job["deadline"] - clock)
        job.update(status="starting", gpu=gpu, gpu_uuid=uuid, command=cmd, pid=None)
        attempt = dict(gpu=gpu, gpu_uuid=uuid, started_at=now(), command=cmd)
        job["attempts"].append(attempt)
        self.save()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", NUMBA_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
        try:
            with Path(job["log"]).open("ab", buffering=0) as stream:
                stream.write((json.dumps(attempt) + "\n").encode())
                process = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True,
                                           stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        except OSError as exc:
            attempt.update(finished_at=now(), error=str(exc))
            finalize(job, None, error=str(exc))
        else:
            self.processes[process.pid] = process
            attempt["pid"] = process.pid
            job.update(status="running", pid=process.pid)
        self.event(job)

    def finished(self, job, code):
        clock = time.monotonic()
        attempt = job["attempts"][-1]
        attempt.update(finished_at=now(), returncode=code)
        exceeded = "timeout_signal" in job
        startup = code == INIT_FAILED and not Path(job["summary"]).exists()
        retry = len(job["attempts"]) - 1
        if startup and not exceeded and clock < job["deadline"] and retry < len(RETRY_DELAYS):
            delay = RETRY_DELAYS[retry]
            attempt.update(retry_delay_s=delay)
            job.update(status="retry_wait", ready=clock + delay)
        else:
            finalize(job, code, exceeded=exceeded or (startup and clock >= job["deadline"]),
                     error="CUDA initialization error 3, retries exhausted" if startup else None)
        self.event(job)
        self.next_poll = 0

    def recover(self):
        same_boot = self.state["boot_id"] == BOOT_ID
        for job in self.jobs:
            if job["status"] in reports.TERMINAL:
                continue
            if not same_boot and "start_clock" in job:
                elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(job["started_at"])).total_seconds()
                job["start_clock"] = time.monotonic() - elapsed
                job["deadline"] = job["start_clock"] + job.get("timeout_seconds", BUDGET)
                if job["status"] == "retry_wait":
                    job["ready"] = time.monotonic() + job["attempts"][-1]["retry_delay_s"]
            if job["status"] in ("starting", "running"):
                pid = find_worker(job) if same_boot else None
                if pid is not None:
                    job.update(status="running", pid=pid)
                    job["attempts"][-1]["pid"] = pid
                    print(f"adopted worker pid={pid}", flush=True)
                else:
                    # No exit status survives an orphaned worker. Only an explicit
                    # startup diagnostic from that PID can justify another attempt.
                    code = None
                    if not Path(job["summary"]).exists() and Path(job["log"]).is_file():
                        marker = f"[cuda-startup pid={job['pid']}] cuda:0 initialization error 3, queued worker"
                        if marker in Path(job["log"]).read_text(errors="replace"):
                            code = INIT_FAILED
                    self.finished(job, code)
            elif Path(job["summary"]).exists():
                finalize(job, None)
                self.event(job)
        self.state["boot_id"] = BOOT_ID
        self.save()

    def tick(self):
        for job in self.running():
            pid = job["pid"]
            process = self.processes.get(pid)
            code = process.poll() if process else None
            if code is not None or (process is None and not is_worker(pid, job["command"])):
                self.processes.pop(pid, None)
                self.finished(job, code)
                continue
            clock = time.monotonic()
            if clock >= job["deadline"]:
                if "timeout_signal" not in job:
                    job["timeout_signal"] = clock
                    self.save()
                    sig = signal.SIGUSR1
                elif clock - job["timeout_signal"] >= FINALIZE_GRACE_SECONDS:
                    sig = signal.SIGKILL
                else:
                    continue
                if is_worker(pid, job["command"]):
                    try:
                        os.killpg(pid, sig)
                    except ProcessLookupError:
                        pass
        for job in self.jobs:
            if job["status"] not in ("retry_wait", "queued") or "deadline" not in job:
                continue
            clock = time.monotonic()
            if clock >= job["deadline"]:
                finalize(job, INIT_FAILED, exceeded=True)
                self.event(job)
                self.next_poll = 0
            elif job["status"] == "retry_wait" and clock >= job["ready"]:
                job.update(status="queued", position=max(j["position"] for j in self.jobs) + 1)
                self.save()
                self.next_poll = 0
        if time.monotonic() < self.next_poll or pool.current_phase(self.jobs) is None:
            return
        self.next_poll = time.monotonic() + self.state.get("poll_seconds", pool.POLL_S)
        view = pool.monitor(self.running())
        view["time"] = now()
        blocked = (view.get("error"), view.get("missing_gpus"),
                   {i: c.get("blocked") for i, c in view["cards"].items()})
        if blocked != self.last_blocked:
            print(f"{now()} monitor={view}", flush=True)
            self.last_blocked = blocked
        while decision := pool.choose(self.jobs, view, self.state["slots_per_gpu"]):
            job, gpu = decision
            self.start(job, gpu, view["cards"][gpu]["uuid"])
            if time.monotonic() >= self.next_poll:
                break
        view["running"] = {j["pid"]: [j["gpu"], j["dataset"], j["method"]] for j in self.running()}
        single._write_json(self.output / "monitor.json", view)

    def run(self):
        self.state.update(status="running", pid=os.getpid())
        (self.output / "pid").write_text(f"{os.getpid()}\n")
        self.recover()
        self.export_progress(self.output, self.jobs)
        with keep_driver(enabled=pool.current_phase(self.jobs) is not None):
            while pool.current_phase(self.jobs) is not None:
                self.tick()
                if pool.current_phase(self.jobs) is not None:
                    time.sleep(.5)
        self.export_final(self.output, self.jobs)
        counts = self.state["counts"]
        status = ("finished_with_failures" if counts.get("failed") else
                  "finished_with_time_limits" if counts.get("timed_out") else "complete")
        self.state.update(status=status, finished_at=now())
        self.save()
        print(f"{now()} {status} {self.state['phases']}", flush=True)
        return int(bool(counts.get("failed")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--resume", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--stack-supplement-from", type=Path, metavar="BATCH_DIR",
                        help="only evaluate the missing Stack/Ours snapshots from a timed-out batch")
    source.add_argument("--memory-supplement-from", type=Path, metavar="MERGED_DIR",
                        help="repeat completed evaluations missing a process GPU memory peak")
    parser.add_argument("--slots-per-gpu", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--edge-strategy", choices=EDGE_STRATEGIES,
                        help="Ours edge generator for new runs (default: legacy)")
    args = parser.parse_args()
    if args.edge_strategy and (args.resume or args.stack_supplement_from or args.memory_supplement_from):
        parser.error("resumes and supplements inherit the original edge strategy")
    if args.resume and (args.stack_supplement_from or args.memory_supplement_from):
        parser.error("--resume reads the source from the saved run")
    if args.dry_run:
        print(json.dumps(plan(None, args.slots_per_gpu, args.stack_supplement_from,
                              args.memory_supplement_from, edge_strategy=args.edge_strategy), indent=2))
        return 0
    output = (args.resume or args.output_dir).resolve()
    (ROOT / "outputs").mkdir(exist_ok=True)
    with (ROOT / "outputs/.batch2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            state = json.loads((output / "summary.json").read_text())
            if state["output_dir"] != str(output) or state["metrics_protocol"] != single.METRICS_PROTOCOL:
                raise ValueError("not a compatible Batch 2 run")
            # A later supplement may have filled missing fields in the published tables.
            merged = state.get("merged_comparison") or state.get("merged_summary")
            if state["status"] == "complete" and merged and Path(merged).is_file():
                print(f"{now()} supplement already complete: {merged}", flush=True)
                return 0
        else:
            output.mkdir(parents=True, exist_ok=True)
            if any(p.name != "nohup.log" for p in output.iterdir()):
                raise FileExistsError("use a new output directory or --resume")
            print(f"{now()} checking Batch 2 inputs in {ROOT} output={output}", flush=True)
            state = plan(output, args.slots_per_gpu, args.stack_supplement_from,
                         args.memory_supplement_from, edge_strategy=args.edge_strategy)
            (output / "logs").mkdir()
        print(f"{now()} planned {state['phases']}", flush=True)
        code = Scheduler(output, state).run()
        if state.get("stack_source") and state["status"] == "complete":
            from scripts import stack_supplement
            state["merged_summary"] = str(stack_supplement.merge(output, state))
            batch._save(output, state)
            print(f"{now()} merged Stack results: {state['merged_summary']}", flush=True)
        if state.get("memory_source") and state["status"] == "complete":
            from scripts import memory_supplement
            state["merged_comparison"] = str(memory_supplement.merge(output, state))
            batch._save(output, state)
            print(f"{now()} merged GPU memory results: {state['merged_comparison']}", flush=True)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
