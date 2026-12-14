"""Read the elapsed time of the training run that produced a selected checkpoint."""

from datetime import datetime
import json
from pathlib import Path


def training_time_metrics(spec):
    result = {"offline_training_s": None, "training_time_status": "unavailable"}
    checkpoint = spec.get("checkpoint")
    if not checkpoint:
        return dict(result, training_time_reason="no selected checkpoint")
    checkpoint = Path(checkpoint).resolve()
    if spec["method"] == "ours":
        source = checkpoint.parent / "status.json"
    elif spec.get("model_source"):
        source = Path(spec["model_source"])
    else:
        return dict(result, training_time_reason="training record not identified")
    result["training_record"] = str(source.resolve())
    try:
        record = json.loads(source.read_text())
        if not isinstance(record, dict):
            raise ValueError("training record must be a JSON object")
        if spec["method"] == "ours":
            record = record.get("jobs", {}).get(spec["dataset"]) or record.get(
                "runs", {}).get(spec["dataset"])
            if not record:
                raise ValueError("dataset missing from training record")
        elif (record.get("dataset") != spec["dataset"]
              or record.get("method") != spec["method"]):
            raise ValueError("training record dataset/method mismatch")
        if record.get("checkpoint") and Path(record["checkpoint"]).resolve() != checkpoint:
            raise ValueError("training record checkpoint mismatch")
        result["training_status"] = record.get("status")
        started = record.get("started_at") or record.get("started")
        finished = record.get("finished_at") or record.get("finished")
        if not isinstance(started, str) or not isinstance(finished, str):
            raise ValueError("training start or finish time missing")
        start = datetime.fromisoformat(started.replace("Z", "+00:00"))
        end = datetime.fromisoformat(finished.replace("Z", "+00:00"))
        if start.utcoffset() is None or end.utcoffset() is None:
            raise ValueError("training timestamps must include their timezone")
        elapsed = (end - start).total_seconds()
        if elapsed < 0:
            raise ValueError("training finish time precedes start time")
        result.update(offline_training_s=elapsed, training_time_status="available",
                      training_started_at=started, training_finished_at=finished)
    except (OSError, ValueError, TypeError, KeyError) as error:
        result["training_time_reason"] = str(error)
    return result
