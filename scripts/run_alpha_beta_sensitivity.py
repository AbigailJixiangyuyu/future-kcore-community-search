"""Fixed-weight CoPGen validation. Run with python -m scripts.run_alpha_beta_sensitivity."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from statistics import fmean

from scripts import batch2_pool as pool, batch2_results as reports
from scripts import evaluate_communities as single, evaluate_communities_batch as batch
from scripts import run_batch2 as runner
from scripts.baseline_calibration import file_hash

PROTOCOL = "fixed_weights_shared_beta_validation_v1"
VALUES = (0.1, 0.3, 0.5, 0.7, 0.9)
ALPHA, BETA = 0.3, 0.5
# Longest first, using the previous validation windows (queries, updates).
WINDOWS = {"Coin": (3300, 33), "Wiki-Talk": (1102, 74),
           "LastFM": (3500, 35), "Email": (1459, 24)}
# Per-process estimates. The pool also reserves 25 GiB system-wide.
HOST_GIB = {"Coin": 16, "Wiki-Talk": 16, "LastFM": 6, "Email": 3}
METRICS = {"node_f1": "mean_f1", "edge_f1": "mean_edge_f1",
           "node_jaccard": "mean_jaccard", "edge_jaccard": "mean_edge_jaccard"}


def configurations():
    yield ALPHA, BETA
    for v in VALUES:
        if v != ALPHA:
            yield v, BETA
        if v != BETA:
            yield ALPHA, v


def plan(output, slots):
    from community.evaluation import BATCH_SIZES

    args = batch.build_parser().parse_args(["--methods", "Ours", "--split", "validation"])
    args.datasets = list(WINDOWS)
    with (single.ROOT / "models/index.csv").open(encoding="utf-8-sig") as stream:
        catalog = {r["dataset"]: r for r in csv.DictReader(stream)
                   if r["method"] == "Ours" and r["status"] == "complete"}
    jobs = []
    for dataset, window in WINDOWS.items():
        row = catalog[dataset]
        checkpoint = single.ROOT / row["checkpoint"]
        if file_hash(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"changed checkpoint: {checkpoint}")
        spec = single.resolve_spec(dataset, "Ours", checkpoint=checkpoint)
        training = single.training_time_metrics(spec)
        samples, cohort = single._cohort(spec, args)
        if (len(samples), cohort["planned_snapshot_updates"]) != window:
            raise ValueError(f"unexpected validation cohort for {dataset}")
        del samples
        for alpha, beta in configurations():
            label = f"a{alpha}_b{beta}"
            job = dict(**spec, **training, **cohort, phase=1, position=len(jobs),
                       status="queued", attempts=[], config_id=label, m=3, k_s=20,
                       checkpoint_sha256=row["checkpoint_sha256"],
                       t_ppr_alpha=alpha, t_ppr_beta=beta, tcs_decay="t_ppr_beta",
                       inference_batch_size=BATCH_SIZES["Ours"], timeout_seconds=runner.BUDGET)
            job.update(pool.resources(job))
            job["host_mib"] = HOST_GIB[dataset] * 1024
            if output is not None:
                job.update(summary=str(output / dataset / label / "summary.json"),
                           log=str(output / "logs" / f"{dataset}__{label}.log"))
            jobs.append(job)
    state = batch._state(args, jobs)
    state.update(experiment=PROTOCOL, output_dir=str(output) if output else None,
                 slots_per_gpu=slots, boot_id=runner.BOOT_ID, events=[],
                 phases=reports.phase_totals(jobs), poll_seconds=2,
                 gpu_reserve_mib=pool.GPU_RESERVE_MIB, host_reserve_mib=pool.HOST_RESERVE_MIB)
    return state


def scores(record):
    return {name: record.get(key) for name, key in METRICS.items()}


def export_progress(output, jobs):
    rows, by_k = [], []
    for job in jobs:
        result = job.get("result", {})
        key = dict(dataset=job["dataset"], alpha=job["t_ppr_alpha"], beta=job["t_ppr_beta"],
                   m=job["m"], k_s=job["k_s"], status=job["status"])
        info = {k: job.get(k) for k in ("gpu", "wall_s", "planned_queries", "planned_snapshot_updates",
                                       "checkpoint_sha256", "summary", "log", "error")}
        info.update({k: result.get(k) for k in ("completed_queries", "query_coverage",
                                                "completed_snapshot_updates", "snapshot_update_coverage")})
        rows.append(dict(**key, **scores(result.get("overall", {})), **info))
        for k in range(3, 8):
            rec = result.get("per_k", {}).get(str(k), {})
            by_k.append(dict(**key, k=k, samples=rec.get("samples"), **scores(rec)))
    reports.write_csv(output / "results.csv", rows)
    reports.write_csv(output / "results_by_k.csv", by_k)


def export_curves(output, jobs):
    # Each curve includes the same measured reference point. No partial averages.
    rows = []
    for axis in ("alpha", "beta"):
        for value in VALUES:
            a, b = (value, BETA) if axis == "alpha" else (ALPHA, value)
            group = [j for j in jobs if (j["t_ppr_alpha"], j["t_ppr_beta"]) == (a, b)
                     and j["status"] == "complete"]
            complete = {j["dataset"] for j in group} == set(WINDOWS)
            means = {key: fmean(j["result"]["overall"][field] for j in group) if complete else None
                     for key, field in METRICS.items()}
            rows.append(dict(axis=axis, value=value, alpha=a, beta=b, datasets=len(group), **means))
    reports.write_csv(output / "curves.csv", rows)


class SensitivityScheduler(runner.Scheduler):
    export_progress = staticmethod(export_progress)
    export_final = staticmethod(export_curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--resume", type=Path)
    parser.add_argument("--slots-per-gpu", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps(plan(None, args.slots_per_gpu), indent=2))
        return 0
    output = (args.resume or args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            state = json.loads((output / "summary.json").read_text())
            if (state.get("experiment") != PROTOCOL or state["output_dir"] != str(output)
                    or state["metrics_protocol"] != single.METRICS_PROTOCOL):
                raise ValueError("incompatible sensitivity run")
        else:
            if any(p.name not in {"nohup.log", "driver.lock", "telemetry"} for p in output.iterdir()):
                raise FileExistsError("use a new output directory or --resume")
            state = plan(output, args.slots_per_gpu)
            (output / "logs").mkdir()
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, pool.DEVICES))
        return SensitivityScheduler(output, state).run()


if __name__ == "__main__":
    raise SystemExit(main())
