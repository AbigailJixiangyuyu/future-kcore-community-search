"""CPU-only accuracy worker for the two Coin paper-generator configurations."""

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

from scripts import evaluate_communities as evaluator
from scripts.baseline_calibration import file_hash
from scripts.evaluation_timeout import evaluation_deadline, EvaluationTimedOut, EvaluationInterrupted


class ComponentCache:
    """Reuse the last nonempty paper component for accuracy evaluation only.

    The threshold BFS is undirected. For fixed t and k, every member has the
    same BFS component and cached coreness values. The paper generator uses q
    only to select the final connected component. Never infer an empty result
    for a different q or share a component across times or k values.
    """
    def __init__(self, adapter):
        if adapter.predictor.edge_strategy != "paper":
            raise ValueError("component reuse requires the paper generator")
        self.adapter = adapter
        self.snapshots = adapter.snapshots
        self.prepare_time = adapter.prepare_time
        self.last = None
        self.hits = 0

    def query_community(self, q, k, t):
        key = (t, k)
        if self.last and self.last[0] == key and q in self.last[1].nodes:
            self.hits += 1
            return self.last[1]
        result = self.adapter.query_community(q, k, t)
        if result.nodes:
            self.last = key, result
        return result


def quality(rows):
    fields = ("f1", "jaccard", "edge_f1", "edge_jaccard", "edge_precision", "edge_recall")

    def average(group):
        if not group:
            return {"samples": 0, "status": "no_samples"}
        return dict(status="complete", samples=len(group),
                    empty_predictions=sum(not r["predicted_node_count"] for r in group),
                    **{"mean_" + f: math.fsum(r[f] for r in group) / len(group) for f in fields})

    return dict(overall=average(rows),
                per_k={str(k): average([r for r in rows if r["k"] == k]) for k in range(3, 8)})


def load_adapter(spec, beta):
    from community.evaluation import build_predictor
    from methods.tcs_representation import TCSStreamingIndex

    adapter = build_predictor(spec, device="cpu", batch_size=512)
    p = adapter.predictor
    if (str(p.device) != "cpu" or p.edge_strategy != "paper" or
            (p.t_ppr.alpha, p.t_ppr.beta, p.t_ppr_index.top_l, p.model.order) != (0.3, 0.5, 20, 4)):
        raise ValueError("unexpected device or model configuration")
    if beta == 0.7:
        # The original training/evaluation used TCS 0.7 independently of T-PPR.
        # Reconstruct the index before loading any history. Never edit weights.
        p.tcs_index = TCSStreamingIndex(p.snapshots, p.model.kmax, beta=beta)
    if not math.isclose(float(p.tcs_index.beta), beta, abs_tol=1e-7):
        raise ValueError("unexpected TCS decay")
    return adapter


def run(job):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("this worker requires CUDA_VISIBLE_DEVICES=''")
    from community.evaluation import iter_query_records
    from community.snapshot_updates import initialize_history, update_snapshot
    from datasets.baseline_eval import query_set_sha256
    import networkit as nk
    import numpy as np
    import torch

    directory = Path(job["summary"]).parent
    directory.mkdir(parents=True, exist_ok=False)
    ds = job["dataset"]
    started = time.monotonic()
    state = dict(dataset=ds, method="Ours", device="cpu", cuda_synchronized=False,
                 edge_strategy="paper", tcs_beta=job["tcs_beta"], t_ppr_beta=0.5, t_ppr_alpha=0.3,
                 metrics_protocol=evaluator.METRICS_PROTOCOL, inference_batch_size=512,
                 checkpoint_sha256=job["checkpoint_sha256"], checkpoint=job["checkpoint"],
                 status="running", phase="preparing", split="test", seed=42, threads=2,
                 completed_queries=0, completed_snapshot_updates=0, component_cache_hits=0)

    def save(**changes):
        state.update(changes, wall_s=time.monotonic() - started)
        evaluator._write_json(directory / "summary.json", state)

    save()
    try:
        with evaluation_deadline(job["timeout_seconds"], started):
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            torch.set_num_threads(2)
            nk.setNumberOfThreads(2)
            args = evaluator.build_parser().parse_args(
                [ds, "Ours", "--device", "cpu", "--edge-strategy", "paper",
                 "--checkpoint", job["checkpoint"]])
            spec = evaluator._resolve_args_spec(args)
            if file_hash(spec["checkpoint"]) != job["checkpoint_sha256"]:
                raise ValueError("checkpoint differs from the reference run")
            samples, cohort = evaluator._cohort(spec, args)
            plan = json.loads(Path(job["reference"]).with_name("planned_queries.json").read_text())
            if ([dict(q=int(r["query"]), k=int(r["k"]), t=int(r["t"])) for r in samples] != plan
                    or cohort["planned_query_set_sha256"] != job["query_set_sha256"]
                    or cohort["planned_snapshot_updates"] != job["planned_snapshot_updates"]):
                raise ValueError("test queries differ from the reference run")
            evaluator.write_query_plan(directory, samples)
            groups = defaultdict(list)
            for sample in samples:
                groups[int(sample["t"])].append(sample)
            save(phase="initializing_history", **cohort)
            print(f"{ds} CPU paper TCS={job['tcs_beta']} queries={len(samples)}", flush=True)
            adapter = load_adapter(spec, job["tcs_beta"])
            initialize_history(adapter, cohort["start_t"], method="Ours", device="cpu")
            predictor = ComponentCache(adapter) if ds == "Stack" else adapter
            records = []
            for t in range(cohort["start_t"], cohort["snapshot_update_end_t"] + 1):
                save(phase="updating", active_t=t)
                update = update_snapshot(adapter, t, method="Ours", device="cpu")
                evaluator._append_record(directory / "snapshot_updates.jsonl", update)
                save(phase="queries", completed_snapshot_updates=state["completed_snapshot_updates"] + 1)
                for row, result in iter_query_records(predictor, groups[t], device="cpu"):
                    if result.nodes and row["q"] not in result.nodes:
                        raise ValueError("query vertex missing from predicted component")
                    row.pop("query_s")  # No timing comparisons with component reuse.
                    records.append(row)
                    evaluator._append_record(directory / "queries.jsonl", row)
                    state["completed_queries"] = len(records)
                    if len(records) % 20 == 0:
                        save()
                save(component_cache_hits=getattr(predictor, "hits", 0))
                print(f"t={t} queries={len(records)}/{len(plan)}", flush=True)
            digest = query_set_sha256([dict(query=r["q"], k=r["k"], t=r["t"]) for r in records])
            if digest != job["query_set_sha256"] or len(records) != len(plan):
                raise ValueError("incomplete query coverage")
            save(status="complete", phase="finished", query_set_sha256=digest,
                 query_coverage=1.0, **quality(records))
    except EvaluationTimedOut:
        save(status="timed_out")
    except EvaluationInterrupted:
        save(status="interrupted")
    except Exception as exc:
        save(status="failed", error=repr(exc))
        traceback.print_exc()
    print(f"{ds} status={state['status']}", flush=True)
    return 0 if state["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(run(json.loads(Path(sys.argv[1]).read_text())))
