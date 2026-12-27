"""Validation-only stratified full-graph edge F1. Each model replays history once."""
import fcntl
import json
import os
import random
import time
import zipfile

import numpy as np

from scripts import baseline_calibration as cal
from scripts.evaluate_communities import _write_json, resolve_spec


# Large draws give EAGLE batches very different numbers of unique endpoints.
# Limit the temporary node representations and allocator cache on a shared card.
EAGLE_REVIEW_BATCH = 8192


def _edge_ids(edges):
    """Pack nonnegative catalog IDs to avoid millions of Python tuples in the history."""
    if not len(edges):
        return np.empty(0, np.int64)
    pairs = np.asarray(edges, dtype=np.int64)[:, :2]
    if pairs.min() < 0 or pairs.max() >= 2 ** 31:
        raise ValueError("node ID outside packed range")
    u, v = pairs.T
    return (np.minimum(u, v) << 32 | np.maximum(u, v))[u != v]


def _unlinked(nodes, blocked, count, rng):
    """Uniform rejection sampling without replacement on sparse graphs."""
    # Shift from dense row-major indices to original node IDs before testing occupancy.
    chosen = set()
    result = []
    for _ in range(100):
        if len(result) == count:
            return result
        a, b = rng.choice(nodes, size=(2, 2 * (count - len(result)) + 32))
        keys = (np.minimum(a, b) << 32 | np.maximum(a, b))[a != b]
        pos = np.searchsorted(blocked, keys)
        found = pos < len(blocked)
        found[found] = blocked[pos[found]] == keys[found]
        for key in keys[~found]:
            if key not in chosen:
                chosen.add(key)
                result.append(key)
                if len(result) == count:
                    return result
    raise ValueError("unable to draw enough distinct unlinked pairs")


def _activity_draws(nodes, recent, blocked, limits, cutpoints, rng):
    """Draw never-linked negatives by previous degree, without forming the full graph."""
    def endpoints(edges):
        return np.searchsorted(nodes, edges >> 32), np.searchsorted(nodes, edges & 0xffffffff)

    degree = np.bincount(np.concatenate(endpoints(recent)), minlength=len(nodes))
    bins = np.searchsorted(cutpoints, degree, side="right")
    groups = [np.flatnonzero(bins == i) for i in range(len(cutpoints) + 1)]
    local = np.empty_like(nodes)
    for group in groups:
        local[group] = np.arange(len(group))
    u, v = endpoints(blocked)
    swap = bins[u] > bins[v]
    u[swap], v[swap] = v[swap], u[swap]
    tags = bins[u] * len(groups) + bins[v]
    for i, left in enumerate(groups):
        for j in range(i, len(groups)):
            right = groups[j]
            mask = tags == i * len(groups) + j
            a, b = local[u[mask]], local[v[mask]]
            # Rank each pair in a rectangle, or the strict triangle within one bin.
            if i == j:
                total = len(left) * (len(left) - 1) // 2
                occupied = b * (b - 1) // 2 + a
            else:
                total = len(left) * len(right)
                occupied = a * len(right) + b
            size = total - len(occupied)
            count = min(limits[0], size // 2)
            limits = limits[1:]
            if count < 1:
                raise ValueError(f"insufficient unlinked pairs in activity stratum {i}{j}")
            # Uniformly sample compact ranks, then skip all occupied ranks.
            occupied.sort()
            ranks = rng.choice(size, size=2 * count, replace=False)
            ranks += np.searchsorted(occupied - np.arange(len(occupied)), ranks, side="right")
            if i == j:
                b = ((1 + np.sqrt(1 + 8 * ranks)) / 2).astype(np.int64)
                a = ranks - b * (b - 1) // 2
            else:
                a, b = np.divmod(ranks, len(right))
            x, y = nodes[left[a]], nodes[right[b]]
            yield size, count, (np.minimum(x, y) << 32) | np.maximum(x, y)


def draw(nodes, history, truth, limits, rng, *, recent=None, cutpoints=None):
    """Return two disjoint equal-size draws per stratum and exact population sizes."""
    eligible = truth[np.isin(truth >> 32, nodes) & np.isin(truth & 0xffffffff, nodes)]
    historical = np.setdiff1d(history, eligible, assume_unique=True)
    blocked = np.union1d(history, eligible)
    sizes = [len(eligible), len(historical)]
    counts = [min(limit, size // 2) for limit, size in zip(limits, sizes)]
    if not all(counts):
        raise ValueError("two nonempty disjoint draws required for each stratum")
    keys = [rng.choice(pool, size=2 * n, replace=False)
            for pool, n in zip([eligible, historical], counts)]
    total = len(nodes) * (len(nodes) - 1) // 2
    if cutpoints is None:
        sizes.append(total - len(blocked))
        counts.append(min(limits[2], sizes[2] // 2))
        if not counts[2]:
            raise ValueError("two nonempty disjoint draws required for unlinked pairs")
        keys.append(np.asarray(_unlinked(nodes, blocked, 2 * counts[2], rng)))
    else:
        for size, count, sample in _activity_draws(nodes, recent, blocked, limits[2:], cutpoints, rng):
            sizes.append(size)
            counts.append(count)
            keys.append(sample)
    if sum(sizes) != total or len(counts) != len(limits):
        raise ValueError("strata do not partition the known graph")
    sampled = np.concatenate([x.reshape(2, -1) for x in keys], axis=1)
    pairs = np.stack((sampled >> 32, sampled & 0xffffffff), axis=-1)
    return pairs, dict(populations=sizes, counts=counts, nodes=len(nodes),
                       truth_edges=len(truth), unseen_edges=len(truth) - len(eligible))


def shared_samples(run, record, snapshots):
    cache = run / "samples" / record["dataset"]
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "manifest.json"
    plan = {k: record[k] for k in ("dataset", "protocol", "prefix_sha256", "targets",
                                   "stratum_limits", "seed", "strata", "replicates")}
    if "degree_cutpoints" in record:
        plan["degree_cutpoints"] = record["degree_cutpoints"]
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest.exists():
            known, rows = set(), []
            history = np.empty(0, np.int64)
            start = 0
            for target in plan["targets"]:
                parts = [history]
                for t in range(start, target):
                    known.update(snapshots[t]["core_dict"])
                    parts.append(_edge_ids(snapshots[t]["edge_list"]))
                start = target
                history = np.unique(np.concatenate(parts))
                nodes = np.asarray(sorted(known), dtype=np.int64)
                truth = np.unique(_edge_ids(snapshots[target]["edge_list"]))
                rng = np.random.default_rng([plan["seed"], target])
                pairs, meta = draw(nodes, history, truth, plan["stratum_limits"], rng,
                                   recent=np.unique(parts[-1]), cutpoints=plan.get("degree_cutpoints"))
                path = cache / f"{target}.npy"
                np.save(path, pairs, allow_pickle=False)
                rows.append(dict(target_t=target, sha256=cal.file_hash(path), **meta))
                print("sample", target, meta, flush=True)
            _write_json(manifest, dict(plan=plan, samples=rows))
        saved = json.loads(manifest.read_text())
        if saved["plan"] != plan or [r["target_t"] for r in saved["samples"]] != plan["targets"]:
            raise ValueError("shared sample plan mismatch")
    return cache, saved["samples"]


def _curve(values, row):
    """Compute F1 steps in descending score order. Unseen positives remain in the denominator."""
    if not np.all(np.isfinite(values)) or len(values) != sum(row["counts"]):
        raise ValueError("invalid score array")
    counts = np.asarray(row["counts"])
    weights = np.repeat(np.asarray(row["populations"]) / counts, counts)
    order = np.argsort(-values, kind="stable")
    tp = np.cumsum(weights[order] * (order < counts[0]))
    predicted = np.cumsum(weights[order])
    return values[order], 2 * tp / (row["truth_edges"] + predicted)


def sweep(samples):
    scores, deltas = [], []
    for values, row in samples:
        values, f1 = _curve(values, row)
        scores.append(values)
        deltas.append(np.diff(f1, prepend=0.))
    # Merge all ties across and within snapshots before considering a cutoff.
    unique, inverse = np.unique(np.concatenate(scores), return_inverse=True)
    gains = np.bincount(inverse, weights=np.concatenate(deltas))
    means = np.cumsum(gains[::-1]) / len(samples)
    index = np.argmax(means.round(12))
    return float(unique[::-1][index]), float(np.clip(means[index], 0., 1.))


def at_cutoff(values, row, threshold):
    counts = np.asarray(row["counts"])
    selected = np.split(values >= threshold, np.cumsum(counts)[:-1])
    hits = np.array([x.sum() for x in selected])
    populations = np.asarray(row["populations"])
    weighted = hits * (populations / counts)
    tp, old_fp, new_fp = weighted[0], weighted[1], weighted[2:].sum()
    f1 = 2 * tp / (row["truth_edges"] + tp + old_fp + new_fp)
    # A balanced companion estimate uses the same scores with a 1:1 prior.
    rates = hits / counts
    unlinked_rate = new_fp / populations[2:].sum()
    balanced = 2 * rates[0] / (1 + rates[0] + .5 * (rates[1] + unlinked_rate))
    return dict(f1=float(f1), hits=hits.tolist(), balanced_f1=float(balanced))


def choose(rows, scores):
    candidates = []
    for coefficient in scores[0]:
        theta, f1 = sweep([(score[coefficient][0], row) for score, row in zip(scores, rows)])
        candidates.append({"lambda": coefficient, "threshold": theta, "validation_f1": f1})
    best = max(candidates, key=lambda c: round(c["validation_f1"], 12))
    samples = []
    for row, score in zip(rows, scores):
        selection, check = [at_cutoff(v, row, best["threshold"]) for v in score[best["lambda"]]]
        samples.append(dict(row, selection=selection, check=check))
    mean = lambda split, key: float(np.mean([r[split][key] for r in samples]))
    if not np.isclose(mean("selection", "f1"), best["validation_f1"], atol=1e-9, rtol=0):
        raise ValueError("cutoff does not reproduce sweep result")
    check_f1 = mean("check", "f1")
    flags = []
    if abs(best["validation_f1"] - check_f1) > .05:
        flags.append("absolute_check_gap_over_0.05")
    if sum(sum(r["check"]["hits"][2:]) for r in samples) < 5:
        flags.append("few_unlinked_false_positives")
    return dict(best, check_f1=check_f1, balanced_f1=mean("selection", "balanced_f1"),
                samples=samples, candidates=candidates, review_flags=flags)


def compare_previous(rows, scores, previous):
    """Apply the old cutoff and lambda to the new holdout, without refitting."""
    check = [at_cutoff(values[previous["lambda"]][1], row, previous["threshold"])
             for row, values in zip(rows, scores)]
    return dict(previous_threshold=previous["threshold"], previous_lambda=previous["lambda"],
                previous_check_f1=float(np.mean([r["f1"] for r in check])),
                previous_unlinked_fp=sum(sum(r["hits"][2:]) for r in check))


def _retry_scores(run, record, previous_sha256):
    """Only a retry in the same run may reuse a complete set of scored snapshots."""
    dataset, method = record["dataset"], record["method"]
    directory = run / dataset / method
    if not all((directory / f"{t}.npz").is_file() for t in record["targets"]):
        return None
    state = json.loads((run / "summary.json").read_text())
    job = next(j for j in state["jobs"] if (j["dataset"], j["method"]) == (dataset, method))
    if (job["attempts"] < 2 or job["previous_sha256"] != previous_sha256
            or state["protocol"] != record["protocol"] or job["targets"] != record["targets"]
            or job["stratum_limits"] != record["stratum_limits"]):
        return None
    if not (run / "samples" / dataset / "manifest.json").is_file():
        return None
    cache, rows = shared_samples(run, record, None)
    keys = cal.LAMBDAS if method == "EAGLE" else (None,)
    scores = []
    for row in rows:
        target = row["target_t"]
        if cal.file_hash(cache / f"{target}.npy") != row["sha256"]:
            raise ValueError("shared sample file changed")
        try:
            with np.load(directory / f"{target}.npz", allow_pickle=False) as data:
                if set(data.files) != set(map(str, keys)):
                    return None
                values = {key: data[str(key)] for key in keys}
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            return None
        if not all(v.shape == (2, sum(row["counts"])) and np.isfinite(v).all() for v in values.values()):
            return None
        scores.append(values)
    print("reusing complete scores from this job", record["targets"], flush=True)
    return cache, rows, scores


def score_job(run, dataset, method, protocol=cal.FAST_PROTOCOL, previous_sha256=None):
    import torch
    started = time.monotonic()
    directory = run / dataset / method
    directory.mkdir(parents=True, exist_ok=True)
    spec = resolve_spec(dataset, method)
    record = cal.binding(spec, protocol)
    cached = None
    if protocol == cal.REVIEW_PROTOCOL:
        previous = cal.read_calibration(spec)
        if (previous["protocol"] != cal.FAST_PROTOCOL or not previous.get("review_flags")
                or cal.file_hash(cal.calibration_path(spec)) != previous_sha256):
            raise ValueError("review requires a matching flagged calibration")
        cached = _retry_scores(run, record, previous_sha256)
    gpu = os.environ["CALIBRATION_GPU_UUID"]
    if cached is None:
        cache, rows, scores = _score_snapshots(run, spec, record, started, gpu)
        peak = torch.cuda.max_memory_allocated(0)
    else:
        cache, rows, scores = cached
        peak = None  # The earlier process exited before reporting its peak.
    if cal.binding(spec, protocol) != record:
        raise ValueError("model or validation inputs changed")
    result = choose(rows, scores)
    if protocol == cal.REVIEW_PROTOCOL:
        result.update(compare_previous(rows, scores, previous), previous_sha256=previous_sha256,
                      reused_scores=cached is not None,
                      check_unlinked_fp=sum(sum(r["check"]["hits"][2:]) for r in result["samples"]))
    record.update(result, elapsed_s=round(time.monotonic() - started, 3), gpu_uuid=gpu,
                  sample_sha256=cal.file_hash(cache / "manifest.json"), peak_allocated_bytes=peak)
    _write_json(directory / "calibration.json", record)
    print("finished", record["threshold"], record["validation_f1"], record["check_f1"], flush=True)


def _score_snapshots(run, spec, record, started, gpu):
    import torch
    from community.evaluation import BATCH_SIZES
    dataset, method = record["dataset"], record["method"]
    directory = run / dataset / method
    random.seed(cal.SEED)
    np.random.seed(cal.SEED)
    torch.manual_seed(cal.SEED)
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one visible GPU")
    torch.cuda.init()
    if str(torch.cuda.get_device_properties(0).uuid) != gpu:
        raise RuntimeError("CUDA device changed")
    batch_size = BATCH_SIZES[method]
    if method == "EAGLE" and record["protocol"] == cal.REVIEW_PROTOCOL:
        batch_size = min(batch_size, EAGLE_REVIEW_BATCH)
        torch.cuda.set_per_process_memory_fraction(.4, 0)
        print("EAGLE review pairs per batch", batch_size, "allocator limit 40%", flush=True)
    print("pid", os.getpid(), dataset, method, gpu, flush=True)
    snapshots, link = cal.load_validation_predictor(spec, "cuda:0", record)
    cache, rows = shared_samples(run, record, snapshots)
    scores = []
    replayed_t = -1
    for row in rows:
        target = row["target_t"]
        path = cache / f"{target}.npy"
        if cal.file_hash(path) != row["sha256"]:
            raise ValueError("shared sample file changed")
        pairs = np.load(path, allow_pickle=False)
        # Chunk long replays for progress reporting. Each intermediate snapshot is observed once.
        while replayed_t < target - 1:
            replayed_t = min(replayed_t + 20, target - 1)
            link.initialize_time(replayed_t)
            print("history", replayed_t, "target", target, "elapsed_s",
                  round(time.monotonic() - started, 2), flush=True)
        with torch.no_grad():
            raw = cal._validation_scores(method, link, pairs.reshape(-1, 2), batch_size)
        if method == "EAGLE" and record["protocol"] == cal.REVIEW_PROTOCOL:
            torch.cuda.empty_cache()
        values = {k: np.asarray(v).reshape(2, -1) for k, v in raw.items()}
        if not all(v.shape == pairs.shape[:2] and np.isfinite(v).all() for v in values.values()):
            raise ValueError("nonfinite or missing pair scores")
        np.savez(directory / f"{target}.npz", **{str(k): v for k, v in values.items()})
        scores.append(values)
        print("scored", target, "pairs", pairs.shape[1] * 2, "elapsed_s",
              round(time.monotonic() - started, 2), flush=True)
    torch.cuda.synchronize(0)
    return cache, rows, scores
