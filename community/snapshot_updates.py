"""Measure snapshot maintenance separately from initialization and queries."""

import math
import time

from datasets.dataset_builder import _build_snapshot
from methods.h_index_representation import DEFAULT_STRUCTURE_ORDER, add_structure_distributions


SNAPSHOT_UPDATE_SCOPE = "raw_observed_graph_to_shared_features_indexes_and_inference_state"


def initialize_history(predictor, start_t, *, device):
    from community.evaluation import synchronize

    synchronize(device)
    started = time.perf_counter()
    if start_t > 0:
        initialize = getattr(predictor, "initialize_time", predictor.prepare_time)
        initialize(start_t - 1)
    synchronize(device)
    return time.perf_counter() - started


def update_snapshot(predictor, t, *, method, device):
    from community.evaluation import synchronize

    snapshots = predictor.snapshots
    # Read input outside the timer; never reuse cached derived feature values.
    observed = snapshots[t]
    edges = observed["edge_list"]
    nodes = observed["core_dict"].keys()
    ours = method == "Ours"
    order = getattr(predictor, "order", DEFAULT_STRUCTURE_ORDER) if ours else 1
    synchronize(device)
    started = time.perf_counter()
    snapshot = _build_snapshot(
        [(int(u), int(v)) for u, v, *_ in edges], nodes=nodes,
        include_components=not ours, include_h_index=ours, h_index_order=order - 1,
    )
    if ours:
        add_structure_distributions(snapshot, predictor.hmax, order=order)
    install = getattr(snapshots, "install_observed_snapshot", None)
    if install is not None:
        install(t, snapshot)
    else:
        snapshots[t] = snapshot
    predictor.prepare_time(t)
    synchronize(device)
    elapsed = time.perf_counter() - started
    return {"t": t, "snapshot_update_s": elapsed}


def aggregate_snapshot_updates(records, planned):
    count = len(records)
    total = math.fsum(row["snapshot_update_s"] for row in records)
    result = {
        "completed_snapshot_updates": count,
        "planned_snapshot_updates": planned,
        "total_snapshot_update_s": total,
        "snapshot_updates_status": "complete" if count == planned and count else (
            "partial" if count else "no_samples"),
    }
    if count:
        result.update(mean_snapshot_update_s=total / count, last_updated_t=records[-1]["t"])
    return result
