"""Sample process memory without charging the probe to query or update timers."""

import csv
import math
import os
import shutil
import subprocess
from threading import Event, Lock, Thread
import time


SAMPLE_INTERVAL_S = 30
PHASES = ("load_and_history", "updates_and_queries")


def empty_report(phases=PHASES, *, interval_s=SAMPLE_INTERVAL_S):
    return {
        "gpu_source": None,
        "sample_interval_s": interval_s,
        "phases": {phase: {"peak_gpu_memory_mib": None, "samples": 0} for phase in phases},
    }


def _gpu_memory_mib(executable, pid):
    try:
        output = subprocess.check_output(
            [executable, "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=1,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    usage = [row[1].strip() for row in csv.reader(output.splitlines())
             if len(row) == 2 and row[0].strip() == str(pid)]
    return sum(map(int, usage)) if usage and all(value.isdigit() for value in usage) else None


class EvaluationResources:
    def __init__(self, path, *, cuda, write_json, pid=None, phases=PHASES,
                 interval_s=SAMPLE_INTERVAL_S):
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("GPU sample interval must be positive and finite")
        self.path = path
        self.write_json = write_json
        self.executable = shutil.which("nvidia-smi") if cuda else None
        self.report = empty_report(phases, interval_s=interval_s)
        self.report["pid"] = os.getpid() if pid is None else pid
        if self.executable:
            self.report["gpu_source"] = "nvidia_smi_compute_process_used_gpu_memory"
        self.event = Event()
        self.lock = Lock()
        self.phase = None
        self.thread = Thread(target=self._poll, daemon=True) if self.executable else None
        self.write_json(self.path, self.report)
        if self.thread:
            self.thread.start()

    def set_phase(self, phase):
        with self.lock:
            self.phase = phase

    def _poll(self):
        interval = self.report["sample_interval_s"]
        next_poll = time.monotonic() + interval
        while not self.event.wait(max(0, next_poll - time.monotonic())):
            with self.lock:
                phase = self.phase
            used = _gpu_memory_mib(self.executable, self.report["pid"])
            next_poll += interval
            # Avoid a burst of catch-up probes after a slow nvidia-smi call.
            now = time.monotonic()
            if next_poll <= now:
                next_poll = now + interval
            with self.lock:
                if phase is None or phase != self.phase or used is None:
                    continue
                result = self.report["phases"][phase]
                peak = result["peak_gpu_memory_mib"]
                result.update(peak_gpu_memory_mib=used if peak is None else max(peak, used),
                              samples=result["samples"] + 1)
                self.write_json(self.path, self.report)

    def stop(self):
        self.event.set()
        if self.thread and self.thread.ident is not None:
            self.thread.join()
