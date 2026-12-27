"""Resource admission for the shared two-GPU Batch 2 queue. No CUDA contexts here."""

import csv
from pathlib import Path
import subprocess

from scripts.batch2_results import TERMINAL

DEVICES = (0, 1)
POLL_S = 5
GPU_RESERVE_MIB = 5 * 1024
HOST_RESERVE_MIB = 25 * 1024
# Initial peak estimates in GiB. Reserve only the part not already seen in free memory.
# Large EAGLE indexes are Python sets on the host.
LARGE_EAGLE = {"Coin", "Wiki-Talk"}
EAGLE_HOST = {"Coin": 76, "Wiki-Talk": 58, "Sup-User": 22, "Ask-Ub": 15,
              "LastFM": 10, "Reddit": 12, "Email": 6}
PRIORITY = [
    ("Coin", "Zebra"), ("Stack", "Ours"), ("Wiki-Talk", "Zebra"),
    ("Coin", "Ours"), ("Wiki-Talk", "Ours"), ("Reddit", "DyG"),
    ("Sup-User", "GMixer"), ("Ask-Ub", "GMixer"), ("Reddit", "TFWave"),
    ("Coin", "EAGLE"), ("Wiki-Talk", "EAGLE"),
]


def resources(job):
    ds, method = job["dataset"], job["method"]
    large = ds in LARGE_EAGLE
    if method == "EAGLE":
        gpu, host = (9 if large else 6), EAGLE_HOST[ds]
    elif ds == "Stack":
        gpu, host = 10, 60
    elif method == "Zebra" and large:
        gpu, host = 7, 24
    elif method == "Ours" and large:
        gpu, host = 4, 26
    else:
        gpu, host = 4, (14 if ds in ("Ask-Ub", "Sup-User") else 8)
    return dict(gpu_mib=gpu * 1024, host_mib=host * 1024,
                exclusive=ds == "Stack" or (method == "EAGLE" and large))


def priority(job):
    pair = job["dataset"], job["method"]
    # Replay-heavy jobs first, then estimated work from query count and training duration.
    return (job["phase"], PRIORITY.index(pair) if pair in PRIORITY else len(PRIORITY),
            -job["planned_queries"] * job["offline_training_s"] ** .5)


def read_kib(path, field):
    with Path(path).open() as stream:
        for line in stream:
            if line.startswith(field + ":"):
                return int(line.split()[1]) // 1024
    raise ValueError(f"missing {field} in {path}")


def nvidia_rows(query):
    text = subprocess.check_output(
        ["nvidia-smi", "--query-" + query, "--format=csv,noheader,nounits"],
        text=True, timeout=2, stderr=subprocess.STDOUT)
    return [[s.strip() for s in row] for row in csv.reader(text.splitlines()) if row]


def monitor(running):
    """Unknown users or invalid telemetry block new admissions. Running work is untouched."""
    try:
        host = read_kib("/proc/meminfo", "MemAvailable")
        cards = {}
        for i, uuid, free in nvidia_rows("gpu=index,uuid,memory.free"):
            if int(i) in DEVICES and uuid.startswith("GPU-") and free.isdigit():
                cards[int(i)] = dict(uuid=uuid, free_mib=int(free), processes={})
        by_uuid = {card["uuid"]: card for card in cards.values()}
        if len(by_uuid) != len(cards):
            raise ValueError("duplicate GPU UUID")
        for uuid, pid, used in nvidia_rows("compute-apps=gpu_uuid,pid,used_gpu_memory"):
            if uuid in by_uuid:
                card = by_uuid[uuid]
                if not (pid.isdigit() and used.isdigit()):
                    card["blocked"] = "invalid process memory"
                else:
                    card["processes"][int(pid)] = int(used)
            elif not uuid.startswith("GPU-"):
                raise ValueError("unidentified GPU process")
        for i, card in cards.items():
            current = [j for j in running if j["gpu"] == i]
            owned = {j["pid"] for j in current if j["gpu_uuid"] == card["uuid"]}
            external = sorted(set(card["processes"]) - owned)
            if external:
                card["external_pids"] = external
                card["blocked"] = "external compute process"
            if len(owned) != len(current):
                card["blocked"] = "device mapping changed"
        anonymous = {}
        for j in running:
            try:
                anonymous[j["pid"]] = read_kib(f"/proc/{j['pid']}/status", "RssAnon")
            except (OSError, ValueError):
                anonymous[j["pid"]] = 0
        return dict(cards=cards, host_available_mib=host, anonymous_mib=anonymous,
                    missing_gpus=sorted(set(DEVICES) - cards.keys()))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        return dict(cards={}, error=str(exc))


def current_phase(jobs):
    return min((j["phase"] for j in jobs if j["status"] not in TERMINAL), default=None)


def choose(jobs, view, slots):
    """Choose one compatible job and device, including all admissions since this poll."""
    phase = current_phase(jobs)
    running = [j for j in jobs if j["status"] == "running"]
    if not view["cards"]:
        return None
    host = view["host_available_mib"] - HOST_RESERVE_MIB
    for j in running:
        host -= max(0, j["host_mib"] - view["anonymous_mib"].get(j["pid"], 0))
    available = []
    for gpu, card in view["cards"].items():
        occupants = [j for j in running if j["gpu"] == gpu]
        if (card.get("blocked") or len(occupants) >= min(3, slots)
                or any(j["exclusive"] for j in occupants)):
            continue
        free = card["free_mib"] - GPU_RESERVE_MIB
        for j in occupants:
            free -= max(0, j["gpu_mib"] - card["processes"].get(j["pid"], 0))
        available.append((len(occupants), -free, gpu))
    for j in sorted(jobs, key=lambda j: j["position"]):
        if j["status"] != "queued" or j["phase"] != phase or j["host_mib"] > host:
            continue
        if j["exclusive"] and phase == 2 and any(r["exclusive"] for r in running):
            continue
        for count, negative_free, gpu in sorted(available):
            if j["gpu_mib"] <= -negative_free and (not j["exclusive"] or not count):
                return j, gpu
    return None
