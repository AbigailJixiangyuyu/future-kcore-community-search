"""Shared cohort, complete community queries, and end-to-end evaluation timing."""

import math
import time
from collections import OrderedDict
from types import SimpleNamespace

import torch

from community.result import CommunityResult
from community.metrics import edge_set_metrics, induced_truth_edges
from datasets.baseline_eval import evaluation_start_t, load_test_samples, non_empty_samples
from datasets.community_eval_builder import set_metrics
from datasets.dataset_builder import load_time_slice_manifest
from methods.baseline_names import AUTHOR_MODELS


KS = (3, 4, 5, 6, 7)
BATCH_SIZES = {
    "ours": 512, "zebra": 65536, "eagle": 65536,
    "swift": 128, "tfwaveformer": 128, "prism": 128,
    "tgat": 128, "tgn": 128, "graphmixer": 128, "dygformer": 128, "eagle_hybrid": 65536,
}
TIMING_SCOPE = "q_k_t_to_materialized_nodes_and_edges_after_snapshot_update"


def select_samples(slices_dir, *, start_t=None, max_samples=None):
    manifest = load_time_slice_manifest(slices_dir)
    count = len(manifest["slices"])
    start_t = evaluation_start_t(count) if start_t is None else start_t
    if not 0 <= start_t < count - 1:
        raise ValueError("start_t must have a next snapshot")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive")
    samples = load_test_samples(slices_dir, count)
    samples = sorted(
        non_empty_samples(s for s in samples if s["t"] >= start_t),
        key=lambda s: (int(s["t"]), int(s["k"]), int(s["query"])),
    )
    if max_samples is not None:
        samples = samples[:max_samples]
    return samples, start_t, count


class OursQueries:
    def __init__(self, predictor):
        self.predictor = predictor
        self.time = None
        self.context = None

    @property
    def snapshots(self):
        return self.predictor.snapshots

    @property
    def hmax(self):
        return self.predictor.hmax

    @property
    def order(self):
        return self.predictor.model.order

    def initialize_time(self, t):
        self.predictor.advance_state(t, auto_save=False)
        for step in range(max(0, t - self.predictor.model.core_lookback + 1), t + 1):
            self.snapshots[step]["core_dict"]

    def prepare_time(self, t):
        if t != self.time:
            self.context = self.predictor.prepare_time(t)
            self.time = t

    def query_community(self, q, k, t):
        self.prepare_time(t)
        context = self.context
        prediction = self.predictor.predict(q, k, t, context=context)
        generated = self.predictor.generate_edges(t, prediction.community, k, context=context)
        return CommunityResult.from_edges(prediction.community, generated.edges)


class ZebraQueries:
    def __init__(self, predictor):
        from community.baselines.zebra_runtime import TimedZebraSession
        self.session = TimedZebraSession(predictor)

    @property
    def snapshots(self):
        return self.session.predictor.snapshots

    def prepare_time(self, t):
        self.session.prepare(t)

    def predict_candidate_edges(self, q, k, t):
        if self.session.t != t:
            self.prepare_time(t)
        graph = self.session.query(q, k, t, candidate_only=True)
        return graph.nodes, graph.iter_edges()

    def query_community(self, q, k, t):
        if self.session.t != t:
            self.prepare_time(t)
        community, graph, _timing = self.session.query(q, k, t)
        return CommunityResult.from_edges(community, graph.induced_edges(community))


def load_link_predictor(spec, *, device):
    """Return snapshots and the checkpoint's link scorer before community recovery."""
    method = spec["method"]
    slices, checkpoint = spec["slices_dir"], spec["checkpoint"]
    if method in AUTHOR_MODELS:
        from datasets.dataset_builder import build_snapshots
        from methods.temporal_links import load_predictor
        snapshots = build_snapshots(slices)[0]
        return snapshots, load_predictor(method, snapshots, checkpoint, device, spec["dataset"])
    if method == "eagle_hybrid":
        from datasets.dataset_builder import build_snapshots
        from methods.eagle import load_paper_predictor
        snapshots = build_snapshots(slices)[0]
        return snapshots, load_paper_predictor(snapshots, spec, device)
    if method == "eagle":
        from community.baselines.eagle import load_eagle_run
        return load_eagle_run(slices, checkpoint, config_path=spec["config"], device=device)
    if method == "prism":
        from methods.prism import load_predictor
        link, snapshots = load_predictor(slices, checkpoint, device)
        return snapshots, link
    if method == "tfwaveformer":
        from methods.tfwaveformer import load_predictor
        link = load_predictor(slices, checkpoint, device)
        return link.snapshots.snapshots, link
    if method == "swift":
        from methods.swift_snapshot import load_predictor
        if torch.device(device).type != "cuda":
            raise ValueError("SWIFT requires a CUDA device and its bundled DGL runtime")
        torch.cuda.set_device(torch.device(device))
        link = load_predictor(slices, checkpoint)
        return link.snapshots.snapshots, link
    if method == "zebra":
        from community.baselines.zebra import DEFAULT_ZEBRA_ROOT, _load_zebra_predictor
        from community.baselines.zebra_runtime import ZebraSnapshotLinks
        from datasets.dataset_builder import build_snapshots
        snapshots = build_snapshots(slices)[0]
        dataset = spec["zebra_dataset"]
        zebra = _load_zebra_predictor(DEFAULT_ZEBRA_ROOT, dataset, checkpoint, device)
        return snapshots, ZebraSnapshotLinks(
            zebra, DEFAULT_ZEBRA_ROOT / "data" / dataset, len(snapshots),
        )
    raise ValueError("unknown link prediction method: " + method)


def build_predictor(spec, *, device, threshold=0.5, batch_size=None):
    method = spec["method"]
    batch_size = BATCH_SIZES[method] if batch_size is None else batch_size
    slices, checkpoint = spec["slices_dir"], spec["checkpoint"]
    if method in AUTHOR_MODELS:
        from community.baselines.temporal_links import TemporalCommunity
        _, link = load_link_predictor(spec, device=device)
        return TemporalCommunity(link, threshold, batch_size)
    if method == "ours":
        from community.ours import _build_predictor
        predictor, _ = _build_predictor(SimpleNamespace(
            slices_dir=slices, checkpoint=checkpoint, device=device, batch_size=batch_size,
        ))
        return OursQueries(predictor)
    if method == "zebra":
        from community.baselines.zebra import _build_predictor, DEFAULT_ZEBRA_ROOT
        predictor, _ = _build_predictor(SimpleNamespace(
            slices_dir=slices, checkpoint=checkpoint, device=device,
            zebra_root=DEFAULT_ZEBRA_ROOT, zebra_dataset=spec["zebra_dataset"],
            threshold=threshold, pair_batch_size=batch_size,
            cache_dir=None, state_cache_dir="",
        ))
        return ZebraQueries(predictor)
    if method in ("eagle", "eagle_hybrid"):
        from community.baselines.eagle import EagleCommunityPredictor
        snapshots, scorer = load_link_predictor(spec, device=device)
        return EagleCommunityPredictor(
            snapshots, scorer, threshold=threshold, pair_batch_size=batch_size,
        )
    if method == "prism":
        from community.baselines.prism import PrismCommunityPredictor
        return PrismCommunityPredictor(slices, checkpoint, device, threshold, batch_size)
    if method == "tfwaveformer":
        from community.baselines.tfwaveformer import TFWaveFormerCommunityPredictor
        snapshots, link = load_link_predictor(spec, device=device)
        return TFWaveFormerCommunityPredictor(
            snapshots, link, threshold=threshold, batch_size=batch_size,
        )
    if method == "swift":
        from community.baselines.swift import SwiftCommunity
        snapshots, link = load_link_predictor(spec, device=device)
        return SwiftCommunity(snapshots, link, threshold, batch_size)
    raise ValueError("unknown method: " + method)


def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def iter_query_records(predictor, samples, *, device):
    """Shared snapshot preparation and metrics are outside the query timer."""
    metric_target_t = None
    metric_target_snapshot = None
    truth_edge_cache = OrderedDict()
    prepared_t = None
    for sample in non_empty_samples(samples):
        q, k, t = (int(sample[key]) for key in ("query", "k", "t"))
        if t != prepared_t:
            predictor.prepare_time(t)
            prepared_t = t
        synchronize(device)
        started = time.perf_counter()
        result = predictor.query_community(q, k, t)
        synchronize(device)
        elapsed = time.perf_counter() - started
        if not isinstance(result, CommunityResult):
            raise TypeError("query must return materialized CommunityResult node and edge sets")
        if metric_target_t != t + 1:
            metric_target_t = t + 1
            metric_target_snapshot = predictor.snapshots[metric_target_t]
            truth_edge_cache.clear()
        truth_nodes = frozenset(sample["community"])
        truth_edges = truth_edge_cache.get(truth_nodes)
        if truth_edges is None:
            truth_edges = induced_truth_edges(metric_target_snapshot, truth_nodes)
            truth_edge_cache[truth_nodes] = truth_edges
            if len(truth_edge_cache) > 32:
                truth_edge_cache.popitem(last=False)
        else:
            truth_edge_cache.move_to_end(truth_nodes)
        yield {
            "q": q, "k": k, "t": t, "target_t": t + 1,
            "truth_size": len(sample["community"]),
            "predicted_node_count": len(result.nodes),
            "predicted_edge_count": len(result.edges),
            **set_metrics(result.nodes, sample["community"]),
            **edge_set_metrics(result.edges, truth_edges),
            "query_s": elapsed,
        }, result


def aggregate_records(records):
    def aggregate(group):
        count = len(group)
        if not count:
            return {"status": "no_samples", "samples": 0}
        return {
            "status": "complete", "samples": count,
            "mean_f1": math.fsum(row["f1"] for row in group) / count,
            "mean_jaccard": math.fsum(row["jaccard"] for row in group) / count,
            "mean_edge_precision": math.fsum(row["edge_precision"] for row in group) / count,
            "mean_edge_recall": math.fsum(row["edge_recall"] for row in group) / count,
            "mean_edge_f1": math.fsum(row["edge_f1"] for row in group) / count,
            "mean_edge_jaccard": math.fsum(row["edge_jaccard"] for row in group) / count,
            "mean_query_s": math.fsum(row["query_s"] for row in group) / count,
            "total_query_s": math.fsum(row["query_s"] for row in group),
        }

    return {
        "overall": aggregate(records),
        "per_k": {str(k): aggregate([r for r in records if r["k"] == k]) for k in KS},
    }
