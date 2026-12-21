"""Bound each training job, including its descendants, to twelve hours."""

import os
import signal
import subprocess


TRAINING_TIMEOUT_SECONDS = 12 * 60 * 60
TERMINATE_GRACE_SECONDS = 10


def stop_training_process(process):
    """The caller must create the worker with start_new_session=True."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait(timeout=TERMINATE_GRACE_SECONDS)
        return
    try:
        process.wait(timeout=TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    # A worker can exit before its children; kill the group even after wait().
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=TERMINATE_GRACE_SECONDS)


def wait_for_training(process):
    try:
        code = process.wait(timeout=TRAINING_TIMEOUT_SECONDS)
    except BaseException:
        stop_training_process(process)
        raise
    stop_training_process(process)
    return code
