"""Measure snapshot maintenance separately from initialization and queries."""

import math
import time

from datasets.dataset_builder import TARGET_KS
from datasets.snapshot_topology import core_numbers, k_core_components, snapshot_csr
from methods.h_index_representation import DEFAULT_STRUCTURE_ORDER, add_structure_distributions


SNAPSHOT_UPDATE_SCOPE = "observed_topology_through_k_core_to_query_ready_state"


def initialize_history(predictor, start_t, *, method, device):
    from community.evaluation import synchronize

    synchronize(device)
    started = time.perf_counter()
    topology = snapshot_csr((), ())
    core_numbers(topology[1], topology[2])
    if method == "Ours":
        from datasets.coreness_prediction_builder import warmup_structure_row_index

        # Charge one-time kernel compilation to initialization, not the first update.
        add_structure_distributions({"edge_list": (), "core_dict": {}}, cmax=0, topology=topology)
        warmup_structure_row_index()
    if start_t > 0:
        initialize = getattr(predictor, "initialize_time", predictor.prepare_time)
        initialize(start_t - 1)
    synchronize(device)
    return time.perf_counter() - started


def update_snapshot(predictor, t, *, method, device):
    from community.evaluation import synchronize

    snapshots = predictor.snapshots
    ours = method == "Ours"
    read_topology = getattr(snapshots, "observed_topology", None)
    if read_topology is not None:
        nodes, edges = read_topology(t)
    else:
        observed = snapshots[t]
        nodes, edges = observed["core_dict"].keys(), observed["edge_list"]
    # The common graph is ready before timing; all graph-derived values are not.
    topology = snapshot_csr(edges, sorted(nodes))
    node_ids, offsets, neighbors = topology
    synchronize(device)
    started = time.perf_counter()
    cores = core_numbers(offsets, neighbors)
    cores_ready = time.perf_counter()
    snapshot = {"edge_list": edges}
    if ours:
        snapshot["core_dict"] = dict(zip(node_ids, cores.tolist()))
        order = getattr(predictor, "order", DEFAULT_STRUCTURE_ORDER)
        add_structure_distributions(snapshot, predictor.hmax, order=order, topology=topology)
    else:
        snapshot["k_core_comps"] = k_core_components(node_ids, offsets, neighbors, cores, TARGET_KS)
    install = getattr(snapshots, "install_observed_snapshot", None)
    if install is not None:
        install(t, snapshot)
    else:
        snapshots[t] = {**snapshots[t], **snapshot}
    features_ready = time.perf_counter()
    if ours:
        predictor.prepare_time(t, topology=topology)
    else:
        predictor.prepare_time(t)
    synchronize(device)
    finished = time.perf_counter()
    return {"t": t, "snapshot_update_s": finished - started,
            "observed_core_s": cores_ready - started,
            "snapshot_feature_preparation_s": features_ready - cores_ready,
            "method_state_update_s": finished - features_ready}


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
