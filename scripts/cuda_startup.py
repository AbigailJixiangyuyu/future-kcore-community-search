"""CUDA lifetime and startup recovery for experiment launchers. No model imports."""

from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import select
import subprocess
import sys
import time
import warnings


RETRY_DELAYS = (5, 15)
# Reserved for workers whose queue schedules its own retries.
INIT_FAILED = 73
_RESTART = "_KCORE_CUDA_RESTART"
_DRIVER_FAILURE = "CUDA driver initialization failed, you might not have a CUDA gpu."


class InitializationError(RuntimeError):
    """Only CUDA initialization error 3, before any experiment work."""


def _log(message):
    print(datetime.now(timezone.utc).isoformat(), f"[cuda-startup pid={os.getpid()}]",
          message, file=sys.stderr, flush=True)


def _log_failure(message, env):
    # Driver initialization can fail before PyTorch can report a UUID.
    visible = env.get("CUDA_VISIBLE_DEVICES")
    gpu = env.get("CALIBRATION_GPU_UUID")
    if not gpu and visible:
        try:
            gpu = subprocess.check_output(
                ["nvidia-smi", "-i", visible, "--query-gpu=uuid", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip().replace("\n", ",")
        except (OSError, subprocess.SubprocessError):
            pass
    _log(f"{message} CUDA_VISIBLE_DEVICES={visible!r} GPU_UUID={gpu or 'unknown'}")


def _uses_cuda(device):
    return device in ("auto", "cuda") or device.startswith("cuda:")


def _hold(device):
    """Run in a separate interpreter. The parent's pipe closing ends the lease."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        if device != "auto":
            raise
        print("unavailable", flush=True)
        return
    code = driver.cuInit(0)
    if code == 3:
        print("initialization_error", flush=True)
        return
    if code == 100 and device == "auto":
        print("unavailable", flush=True)
        return
    if code:
        raise RuntimeError(f"cuInit returned {code}")
    index = int(device.split(":")[1]) if ":" in device else 0
    handle = ctypes.c_int()
    code = driver.cuDeviceGet(ctypes.byref(handle), index)
    if code:
        raise RuntimeError(f"cuDeviceGet({index}) returned {code}")
    # No primary context, GPU tensors or background kernels in this process.
    print("ready", flush=True)
    sys.stdin.buffer.read()


def _close(process):
    process.stdin.close()
    process.stdout.close()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def retry_delay(attempt, deadline):
    if attempt >= len(RETRY_DELAYS):
        return None
    delay = RETRY_DELAYS[attempt]
    if deadline is not None and time.monotonic() + delay >= deadline:
        return None
    return delay


@contextmanager
def keep_driver(device="cuda:0", *, env=None, enabled=True, deadline=None):
    """Hold cuInit across workers, using the workers' CUDA_VISIBLE_DEVICES."""
    if not enabled or not _uses_cuda(device):
        yield
        return
    for attempt in range(len(RETRY_DELAYS) + 1):
        timeout = 30 if deadline is None else min(30, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("batch deadline reached before CUDA startup")
        process = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), "hold", device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True,
        )
        try:
            if not select.select([process.stdout], [], [], timeout)[0]:
                raise TimeoutError("CUDA keepalive did not report readiness")
            status = process.stdout.readline().strip()
            if status == "ready":
                _log(f"keeping driver alive for {device}, helper pid={process.pid}")
                try:
                    yield
                finally:
                    if process.poll() is not None:
                        _log(f"helper pid={process.pid} exited early, code={process.returncode}")
                return
            if status == "unavailable" and device == "auto":
                yield
                return
            if status != "initialization_error":
                raise RuntimeError(f"CUDA keepalive failed for {device}, see helper stderr")
        finally:
            _close(process)
        _log_failure(f"cuInit error 3, helper pid={process.pid}, attempt={attempt + 1}",
                     os.environ if env is None else env)
        delay = retry_delay(attempt, deadline)
        if delay is None:
            raise InitializationError("cuInit error 3, no further retries")
        _log(f"restarting helper in {delay}s")
        time.sleep(delay)


def _initialize(device):
    import torch

    try:
        # Convert the specific PyTorch 2.8 warning to an exception before a
        # failed enumeration can become a cached zero or a silent CPU run.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="CUDA initialization:.*", category=UserWarning)
            available = torch.cuda.is_available()
            if not available:
                if device == "auto":
                    return
                raise RuntimeError(f"CUDA requested but unavailable: {device}")
            torch.cuda.init()
            torch.cuda.get_device_properties(0 if device == "auto" else torch.device(device))
    except (UserWarning, RuntimeError) as exc:
        message = str(exc).removeprefix("CUDA initialization: ")
        if message.split(" (Triggered internally")[0] != _DRIVER_FAILURE:
            raise
        raise InitializationError(str(exc)) from exc


def initialize_worker(device, *, timeout_seconds=None, queued=False, restart=False):
    """Call once in a fresh CLI before producing artifacts or loading a model.

    For serial CLI workers, exec replaces the process image, clearing CUDA and
    PyTorch state while preserving the supervisor's PID, process group, log
    handles and deadline. A shared queue instead receives INIT_FAILED.
    """
    if not _uses_cuda(device):
        return
    attempt, started = 0, time.monotonic()
    if restart and _RESTART in os.environ:
        attempt, started = json.loads(os.environ.pop(_RESTART))
    deadline = None if timeout_seconds is None else started + timeout_seconds
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("CUDA startup deadline reached")
    try:
        _initialize(device)
    except InitializationError as exc:
        context = "queued worker" if queued else f"attempt={attempt + 1}"
        _log_failure(f"{device} initialization error 3, {context}: {exc}", os.environ)
        if queued:
            raise SystemExit(INIT_FAILED) from exc
        delay = retry_delay(attempt, deadline)
        if not restart or delay is None:
            raise
        _log(f"restarting interpreter in {delay}s, retry {attempt + 1}/{len(RETRY_DELAYS)}")
        time.sleep(delay)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("CUDA startup deadline reached") from exc
        env = dict(os.environ, **{_RESTART: json.dumps([attempt + 1, started])})
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("CUDA startup deadline reached")
    if attempt:
        _log(f"{device} initialized after {attempt} retries")
    return time.monotonic() - started


def training_command(command, device="cuda:0", *, queued=False):
    """Run a Python training module or script behind the same startup barrier."""
    if not _uses_cuda(device):
        return command
    python, *args = map(str, command)
    if args[0] == "-u":
        args.pop(0)
    action = "train-queued" if queued else "train"
    return [python, "-u", str(Path(__file__).resolve()), action, device, *args]


def _train(device, args, *, queued=False):
    if queued:
        initialize_worker(device, queued=True)
        import torch
        expected = os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-")
        if (torch.cuda.device_count() != 1 or
                str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") != expected):
            raise RuntimeError("queued training GPU UUID mismatch")
        print(f"CUDA ready pid={os.getpid()} gpu={expected}", flush=True)
    else:
        initialize_worker(device, restart=True)
    if args[0] == "-m":
        sys.path[0] = os.getcwd()
        sys.argv = args[1:]
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        sys.path[0] = str(Path(args[0]).resolve().parent)
        sys.argv = args
        runpy.run_path(args[0], run_name="__main__")


def _preflight(uuid):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import evaluate_communities
    import networkit
    import numpy
    import torch
    from community.evaluation import build_predictor

    initialize_worker("cuda:0", restart=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected one visible GPU")
    props = torch.cuda.get_device_properties(0)
    if str(props.uuid).removeprefix("GPU-") != uuid.removeprefix("GPU-"):
        raise RuntimeError("CUDA device does not match nvidia-smi")
    x = torch.ones((128, 128), device="cuda:0", requires_grad=True)
    y = x @ x
    y.sum().backward()
    torch.cuda.synchronize(0)
    if not (y == 128).all().item() or not (x.grad == 256).all().item():
        raise RuntimeError("CUDA matrix or gradient check failed")
    free, _ = torch.cuda.mem_get_info(0)
    print(f"{props.name} · PyTorch {torch.__version__} · CUDA {torch.version.cuda} · 当前可用显存 {free/2**30:.2f} GiB")


if __name__ == "__main__":
    action, value, *args = sys.argv[1:]
    if action == "hold":
        _hold(value)
    elif action in ("train", "train-queued"):
        _train(value, args, queued=action == "train-queued")
    elif action == "preflight":
        _preflight(value)
    else:
        raise SystemExit(f"unknown CUDA startup action: {action}")
