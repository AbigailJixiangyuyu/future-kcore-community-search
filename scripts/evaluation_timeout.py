"""Bound evaluation wall time while retaining completed-query summaries."""

from contextlib import contextmanager
import os
import signal
import subprocess
import time


EVALUATION_TIMEOUT_SECONDS = 6 * 60 * 60
FINALIZE_GRACE_SECONDS = 10


class EvaluationTimedOut(BaseException):
    """Interrupt a query without treating an incomplete result as a sample."""


class EvaluationInterrupted(BaseException):
    """A manual stop is resumable, unlike a terminal time-limit result."""


@contextmanager
def evaluation_deadline(seconds, started):
    def timeout_handler(_signal, _frame):
        raise EvaluationTimedOut()

    def stop_handler(_signal, _frame):
        raise EvaluationInterrupted()

    previous = {}
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    entered = time.perf_counter()
    try:
        for name, handler in ((signal.SIGALRM, timeout_handler),
                              (signal.SIGUSR1, timeout_handler),
                              (signal.SIGTERM, stop_handler)):
            previous[name] = signal.signal(name, handler)
        remaining = seconds - (time.perf_counter() - started)
        if remaining <= 0:
            raise EvaluationTimedOut()
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for name, handler in previous.items():
            signal.signal(name, handler)
        if previous_timer[0]:
            remaining = max(0.000001, previous_timer[0] - (time.perf_counter() - entered))
            signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])


def _signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def wait_for_evaluation(process, seconds):
    """Worker must have start_new_session=True; always clean up its descendants."""
    exceeded = False
    try:
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            exceeded = True
            # Request the worker's partial summary before the hard-stop fallback.
            _signal_group(process, signal.SIGUSR1)
            try:
                code = process.wait(timeout=FINALIZE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                _signal_group(process, signal.SIGKILL)
                code = process.wait(timeout=FINALIZE_GRACE_SECONDS)
        return code, exceeded
    finally:
        _signal_group(process, signal.SIGKILL)
        process.wait(timeout=FINALIZE_GRACE_SECONDS)
