"""Calibrate the six formal baselines on validation snapshots without testing."""

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import time
import traceback

import torch

from methods.baseline_names import DISPLAY_NAMES, FORMAL
from scripts.baseline_calibration import calibrate, read_calibration
from scripts.evaluate_communities import FORMAL_DATASETS, _write_json, resolve_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=FORMAL_DATASETS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs = [resolve_spec(args.dataset, method) for method in FORMAL]
    print(f"pid={os.getpid()} device={args.device} output={output}", flush=True)
    fields = ["dataset", "method", "display_name", "status", "threshold", "lambda",
              "validation_f1", "sample_sha256", "seconds", "checkpoint"]
    failed = 0
    with (output / "thresholds.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        stream.flush()
        for index, spec in enumerate(jobs, 1):
            method = spec["method"]
            name = DISPLAY_NAMES[method]
            started = time.monotonic()
            timestamp = datetime.now(timezone.utc).isoformat()
            print(f"{timestamp} [{index}/{len(jobs)}] {name} started", flush=True)
            row = dict(dataset=args.dataset, method=method, display_name=name,
                       checkpoint=spec["checkpoint"])
            try:
                if not spec["checkpoint"]:
                    raise FileNotFoundError(f"No checkpoint for {name}")
                torch.manual_seed(42)
                calibrate(spec, args.device)
                record = read_calibration(spec)
                _write_json(output / f"{method}.json", {
                    **record, "checkpoint": spec["checkpoint"], "device": args.device,
                    "started_at": timestamp, "display_name": name,
                })
                row.update(status="complete", threshold=record["threshold"],
                           validation_f1=record["validation_f1"], sample_sha256=record["sample_sha256"])
                row["lambda"] = record["lambda"]
            except Exception:
                traceback.print_exc()
                row["status"] = "failed"
                failed += 1
            row["seconds"] = round(time.monotonic() - started, 3)
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)
    print(f"complete={len(jobs) - failed} failed={failed}", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
