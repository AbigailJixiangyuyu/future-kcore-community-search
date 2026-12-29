"""Preserve validated checkpoints and install only normally finished models."""
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile

from datasets.baseline_split import CURRENT_SPLIT, training_boundaries
from scripts.baseline_training_batch import ROOT, _write_json


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def restore_wiki(job):
    import torch
    from methods.tfwave import load_runtime

    source = ROOT / "archive/over-budget-models/Wiki-Talk/TFWave"
    record = read(source / "training.json")
    path = source / "best.pt"
    count = job["snapshot_count"]
    predictor = load_runtime().TFWaveFormerSnapshotPredictor(range(count), checkpoint=path)
    meta = predictor.training_metadata
    previous = ROOT / job["source_record"]
    original = read(previous)
    raw = previous.parents[1] / "artifacts/tfwaveformer/wiki-talk-temporal/best.pt"
    state, old = [torch.load(p, map_location="cpu", weights_only=True)["state_dict"]
                  for p in (path, raw)]
    seconds = (datetime.fromisoformat(original["finished_at"]) -
               datetime.fromisoformat(original["started_at"])).total_seconds()
    if not (record["status"] == original["status"] == "complete" and
            digest(path) == record["checkpoint_sha256"] and
            meta["split_rule"] == CURRENT_SPLIT and meta["dataset"] == "Wiki-Talk" and
            meta["snapshot_count"] == count and 0 < seconds <= job["timeout_seconds"] and
            (meta["train_end_t"], predictor.fit_end_t) == training_boundaries(count) and
            state.keys() == old.keys() and all(torch.equal(state[k], old[k]) for k in state)):
        raise ValueError("historical Wiki-Talk checkpoint mismatch")
    job.update(status="complete", elapsed_s=round(seconds), checkpoint=str(path),
               artifact=str(source), checkpoint_sha256=digest(path), restored=True,
               started_at=original["started_at"], finished_at=original["finished_at"],
               patience=meta["patience"], best_epoch=torch.load(
                   path, map_location="cpu", weights_only=True)["epoch"] + 1)


def finalize(job, timed_out):
    """On timeout use only atomically saved, fully validated epoch weights."""
    method, ds = job["method"], job["dataset"]
    folder = Path(job["batch_dir"]) / "artifacts" / method
    artifact = folder / ds
    path = artifact / "best.pt"
    if method == "EAGLE":
        runs = list(folder.glob(ds + "-*/run.json"))
        if runs:
            artifact = runs[0].parent
            path = Path(read(runs[0])["checkpoint"])
            for name in ("training_node_mapping.csv", "inference_config.json"):
                if not (artifact / name).is_file():
                    raise ValueError("missing EAGLE " + name)
    if not path.exists():
        if timed_out:
            job.update(status="timed_out")
            return
        raise ValueError("training exited without a checkpoint")
    import torch
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if method != "EAGLE":
        meta = weights["training"] if method == "TFWave" else weights
        if (meta["dataset"] != ds or meta["split_rule"] != CURRENT_SPLIT or
                (meta["train_end_t"], meta["fit_end_t"]) != training_boundaries(job["snapshot_count"])):
            raise ValueError("mismatched training metadata")
        best = weights["epoch"] + int(method == "TFWave")
        job.update(best_epoch=best, completed_epochs=max(job.get("completed_epochs", 0), best))
        if method == "Zebra":
            from methods.zebra import verify_checkpoint
            # A deadline may fall between the checkpoint and sidecar renames.
            info = {k: v for k, v in weights.items() if k not in ("weights", "epoch", "val_ap")}
            info.update(best_epoch=best, completed_epochs=job["completed_epochs"])
            _write_json(artifact / "best.pt.split.json", info)
            verify_checkpoint(path, job["slices_dir"], ds, job["snapshot_count"])
            for name in ("node_mapping.csv", f"ml_{ds}.csv"):
                if not (artifact / ds / name).is_file():
                    raise ValueError("missing Zebra " + name)
        weights = weights["state_dict" if method == "TFWave" else "weights"]
    if not weights or not all(torch.isfinite(t).all().item() for t in weights.values()):
        raise ValueError("invalid model weights")
    job.update(status="budget_limited" if timed_out else "complete", artifact=str(artifact),
               checkpoint=str(path), checkpoint_sha256=digest(path))
    if method in ("EAGLE", "TFWave"):
        run = read(artifact / "run.json")
        run.update(status=job["status"], checkpoint=str(path))
        _write_json(artifact / "run.json", run)


def replace_file(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        tmp = Path(stream.name)
    tmp.replace(path)


def install(job):
    """Stage new files, keep a live index, and never replace an existing model."""
    if job["status"] != "complete":
        raise ValueError("only complete models can enter the formal catalog")
    ds, method = job["dataset"], job["method"]
    root = ROOT / "models"
    dest = root / ds / method
    src = Path(job["artifact"])
    index = root / "index.csv"
    sums = root / "SHA256SUMS"
    original = {p: p.read_bytes() for p in (index, sums)}
    hashes = {name: h for h, name in (line.split("  ", 1) for line in sums.read_text().splitlines())}
    if hashes["index.csv"] != digest(index):
        raise ValueError("index changed outside catalog")
    rows = list(csv.DictReader(io.StringIO(original[index].decode())))
    row, = [r for r in rows if (r["dataset"], r["method"]) == (ds, method)]
    if dest.exists() or row["checkpoint"] or row["status"] == "complete":
        raise FileExistsError(dest)
    filename = "best.pth" if method == "EAGLE" else "best.pt"
    record = dict(job, artifact=str(dest), checkpoint=str(dest / filename))
    row.update(status="complete", elapsed_s=job["elapsed_s"],
               checkpoint=str((dest / filename).relative_to(ROOT)),
               checkpoint_sha256=job["checkpoint_sha256"],
               model_source=str((dest / "training.json").relative_to(ROOT)),
               source_record=job.get("source_record") or str(Path(job["job_path"]).relative_to(ROOT)))
    stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".staging-"))
    try:
        shutil.copy2(job["checkpoint"], stage / filename)
        if digest(stage / filename) != job["checkpoint_sha256"]:
            raise ValueError("copy mismatch")
        _write_json(stage / "training.json", record)
        if method == "EAGLE":
            for name in ("training_node_mapping.csv", "inference_config.json"):
                shutil.copy2(src / name, stage / name)
            row["config"] = str((dest / "inference_config.json").relative_to(ROOT))
        if method == "Zebra":
            shutil.copy2(src / "best.pt.split.json", stage)
            shutil.copytree(src / ds, stage / ds)
        if (src / "run.json").exists():
            run = read(src / "run.json")
            run.update(checkpoint=record["checkpoint"])
            if method == "EAGLE":
                run.update(inference_config=str(dest / "inference_config.json"))
            _write_json(stage / "run.json", run)
        for p in stage.rglob("*"):
            if p.is_file():
                hashes[str(dest.relative_to(root) / p.relative_to(stage))] = digest(p)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        data = buf.getvalue().encode()
        hashes["index.csv"] = hashlib.sha256(data).hexdigest()
        if dest.exists() or any(p.read_bytes() != saved for p, saved in original.items()):
            raise RuntimeError("concurrent catalog change")
        stage.rename(dest)
        try:
            replace_file(index, data)
            replace_file(sums, "".join(f"{hashes[n]}  {n}\n" for n in sorted(hashes)).encode())
        except BaseException:
            dest.rename(stage)
            for p, saved in original.items():
                replace_file(p, saved)
            raise
        job["installed"] = str(dest / filename)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
