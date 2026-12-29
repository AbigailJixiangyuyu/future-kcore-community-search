"""Shared cohort, complete community queries, and end-to-end evaluation timing."""

import math
import time
from collections import OrderedDict
from types import SimpleNamespace

import torch

from community.result import CommunityResult
from community.metrics import edge_set_metrics, induced_truth_edges
from datasets.baseline_eval import (
    evaluation_window, load_test_samples, load_validation_samples, non_empty_samples,
)
from datasets.community_eval_builder import set_metrics
from datasets.dataset_builder import load_time_slice_manifest
from methods.baseline_names import AUTHOR_MODELS
from methods.edge_generation import DEFAULT_EDGE_STRATEGY


KS = (3, 4, 5, 6, 7)
BATCH_SIZES = {
    "Ours": 512, "TFWave": 128,
    "Zebra": 2048, "TGN": 128, "GMixer": 128, "DyG": 128, "EAGLE": 65536,
}
TIMING_SCOPE = "q_k_t_to_materialized_nodes_and_edges_after_snapshot_update"


def select_samples(slices_dir, *, split="test", start_t=None, max_samples=None):
    manifest = load_time_slice_manifest(slices_dir)
    count = len(manifest["slices"])
    start_t, end_t = evaluation_window(count, split, start_t)
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive")
    samples = (load_validation_samples(slices_dir, manifest) if split == "validation"
               else load_test_samples(slices_dir, count))
    samples = sorted(
        non_empty_samples(s for s in samples if start_t <= s["t"] <= end_t),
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

    def prepare_time(self, t, *, topology=None):
        if t != self.time:
            self.context = self.predictor.prepare_time(t, topology=topology)
            self.time = t

    def query_community(self, q, k, t):
        self.prepare_time(t)
        context = self.context
        prediction = self.predictor.predict(q, k, t, context=context)
        generated = self.predictor.generate_edges(t, prediction.community, k, context=context, q=q)
        return CommunityResult.from_edges(generated.nodes, generated.edges)


def load_link_predictor(spec, *, device):
    """Return snapshots and the checkpoint's link scorer before community recovery."""
    method = spec["method"]
    slices, checkpoint = spec["slices_dir"], spec["checkpoint"]
    if method == "Zebra":
        from datasets.dataset_builder import build_snapshots
        from methods.zebra import ZebraLinks
        snapshots = build_snapshots(slices)[0]
        return snapshots, ZebraLinks(snapshots, spec, device)
    if method in AUTHOR_MODELS:
        from datasets.dataset_builder import build_snapshots
        from methods.temporal_links import load_predictor
        snapshots = build_snapshots(slices)[0]
        return snapshots, load_predictor(method, snapshots, checkpoint, device, spec["dataset"])
    if method == "EAGLE":
        from datasets.dataset_builder import build_snapshots
        from methods.eagle import load_paper_predictor
        snapshots = build_snapshots(slices)[0]
        return snapshots, load_paper_predictor(snapshots, spec, device)
    if method == "TFWave":
        from methods.tfwave import load_predictor
        link = load_predictor(slices, checkpoint, device, dataset=spec["dataset"])
        return link.snapshots.snapshots, link
    raise ValueError("unknown link prediction method: " + method)


def build_predictor(spec, *, device, threshold=0.5, batch_size=None):
    method = spec["method"]
    batch_size = BATCH_SIZES[method] if batch_size is None else batch_size
    slices, checkpoint = spec["slices_dir"], spec["checkpoint"]
    if method in AUTHOR_MODELS or method == "Zebra":
        from community.baselines.temporal_links import TemporalCommunity
        _, link = load_link_predictor(spec, device=device)
        return TemporalCommunity(link, threshold, batch_size)
    if method == "Ours":
        from community.ours import _build_predictor
        predictor, _ = _build_predictor(SimpleNamespace(
            slices_dir=slices, checkpoint=checkpoint, device=device, batch_size=batch_size,
            edge_strategy=spec.get("edge_strategy", DEFAULT_EDGE_STRATEGY),
            t_ppr_alpha=spec.get("t_ppr_alpha"), t_ppr_beta=spec.get("t_ppr_beta"),
        ))
        return OursQueries(predictor)
    if method == "EAGLE":
        from community.baselines.eagle import EagleCommunityPredictor
        snapshots, scorer = load_link_predictor(spec, device=device)
        return EagleCommunityPredictor(
            snapshots, scorer, threshold=threshold, pair_batch_size=batch_size,
        )
    if method == "TFWave":
        from community.baselines.tfwaveformer import TFWaveFormerCommunityPredictor
        snapshots, link = load_link_predictor(spec, device=device)
        return TFWaveFormerCommunityPredictor(
            snapshots, link, threshold=threshold, batch_size=batch_size,
        )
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
