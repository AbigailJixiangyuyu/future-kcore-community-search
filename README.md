# Future k-core Community Search on Temporal Graphs

Given a query `(q, k, t)`, predict the community containing node `q` in
snapshot `t+1` using only snapshots through `t`. Snapshot indices are zero-based;
community evaluation uses `k=3..7`.

## Methods

- **Ours:** Predict next-snapshot node coreness on demand, select a community by
  BFS over the cumulative historical graph, then generate edges among the
  selected nodes. Edge generation does not perform a final k-core decomposition.
- **Formal baselines:** DyG, TFWave, TGN, GMixer, Zebra and EAGLE.
  Each scores historical candidate edges and
  recovers the connected k-core containing `q`.

Community entry points live in `community/`:
`community/ours.py` selects BFS nodes,
`community/generated_edges.py` returns nodes and edges, and
`community/baselines/` contains the link-prediction baselines.
Its `baseline_graph.py` holds the community recovery code.
`training/` holds our training commands, `methods/` holds prediction/model
adapters, and `third_party/` contains upstream baseline source. Batch Ours
evaluation uses the complete node-and-edge pipeline.

## Setup And Data

Use Python 3 with PyTorch, NumPy, Networkit, and Numba:

```bash
python -m pip install torch numpy scipy networkit numba
```

Baseline models have additional dependencies; see `third_party/README.md`.
Datasets, model checkpoints, and native
build outputs are not included in Git.

Place timestamp-sorted, integer `u,v,ts` records in
`data/<dataset>/<dataset>.csv`, with that header. For raw edge lists, see
`python -m datasets.standardize_temporal_dataset --help`. Create indexed time
windows before training or evaluating:

```bash
python -m datasets.build_time_slices Email 302400 604800
```

This command **rebuilds** the dataset's time-slice configuration and its
derived caches. Use indexed CSV windows and version 3 snapshot caches.
Prepare the shared query samples before launching a batch:

```bash
python -m datasets.community_eval_builder data/Email/time_slices/step_302400_window_604800
```

Snapshots and evaluation samples are cached under
`data/<dataset>/time_slices/step_<step>_window_<window>/` on first use.

| Dataset | Window | Evaluation k |
| --- | --- | --- |
| Email | week | 3-7 |
| LastFM | 4 weeks | 3-7 |
| Reddit | 3 days | 3-7 |
| Ask-Ub | 4 weeks | 3-7 |
| Sup-User | 4 weeks | 3-7 |
| Coin | day | 3-7 |
| Wiki-Talk | week | 3-7 |
| Stack | 4 weeks | 3-7 |

Use these case-sensitive names in commands, directories and result records.
For example, Email's source file is `data/Email/Email.csv`.
Historical run records and delivery archives are unchanged and are not
automatically selected by the new names.

## Experiment Commands

Run these modules with `python -m` from the project root:

| Module | Purpose |
| --- | --- |
| `scripts.launch_ours_training` | Launch or inspect an Ours training batch. |
| `scripts.baseline_training_batch` | Launch or inspect a baseline training batch. |
| `scripts.evaluate_baselines_two_stage` | Calibrate on validation, then score held-out edges and communities. |
| `scripts.evaluate_communities` | Inspect or evaluate one dataset and method. |
| `scripts.evaluate_communities_batch` | Evaluate available models with a shared query cohort and frozen thresholds. |

The remaining `scripts/` modules implement calibration, edge metrics, training
time reporting, or time limits. Data preparation commands live under `datasets/`.

## Independent baseline experiments

The batch launcher starts a background supervisor and prints the batch path.
Each model has a separate training process, log, checkpoint and calibration.
The Ours and baseline batch launchers enforce a twelve-hour wall-time limit
per model and dataset. Timed-out jobs are stopped before the next job starts.
MOOC is excluded from formal training and default evaluation batches.
Use `--methods` with the case-sensitive names DyG, TFWave, TGN, GMixer, Zebra
or EAGLE to select a subset of baselines.
The baseline CLI defaults to Email, Reddit, LastFM and Wiki-Talk.
For sparse runs, repeat `--job DATASET:METHOD` instead of taking a Cartesian product.

```bash
python -m scripts.baseline_training_batch launch --datasets Email
# After training: validate, evaluate sampled test edges and community queries
python -m scripts.evaluate_baselines_two_stage --datasets Email
# Evaluate again using the frozen thresholds, including Ours if available
python -m scripts.evaluate_communities_batch --datasets Email

# One epoch, isolated from normal checkpoint discovery:
python -m scripts.baseline_training_batch launch --datasets Email \
  --methods GMixer DyG EAGLE --smoke
# Set BATCH to the printed directory; wait for all three jobs to complete.
python -m scripts.baseline_training_batch status "$BATCH"
python -m scripts.evaluate_baselines_two_stage --datasets Email \
  --methods GMixer DyG EAGLE --smoke-batch "$BATCH"
```

The smoke check uses the complete validation window, one test snapshot and
ten community queries. Smoke checkpoints require explicit selection. See
[model sources](third_party/README.md) for revisions. Zebra uses streaming
T-PPR (top 20), batches of 200 and validation AP for model selection. Each
run stores its converted events, mappings, best weights and split/hashes
under `artifacts/Zebra/DATASET`. TGN uses one attention layer with 10
neighbors, GRU memory, identity messages and last-message aggregation.

These are author models under this project's snapshot protocol, not reproductions
of the papers' event-level experiments. TGN, GMixer and DyG use the same chronological split,
zero attributes, snapshot timestamps, 1:1 negative sampling, and mean logits
over both edge directions. Training makes one optimizer step per labeled
snapshot and selects by validation loss. TGN commits observed edges only
after all predictions for the snapshot and rebuilds memory at inference.
GMixer uses its standalone upstream Mixer and a sparse one-hop projection
of training-node one-hot features (unknown column for later nodes). DyG
jointly encodes both endpoints.
EAGLE trains Time on a train/validation-only event export, updates T-PPR
on observed edges, and combines the two scores using Eq. (11).

## Train And Predict

Train a coreness model for a prepared slice configuration:

```bash
python -m training.ours data/Email/time_slices/step_302400_window_604800
```

The default Ours checkpoint is saved under that slice directory's
`model_cache/`. The formal weights in `models/<dataset>/Ours/best.pt` use
the active `b` structure pooling. The loader requires matching architecture
markers, float32 features and weights, and current-snapshot structures.
The experimental `target_residual` architecture is not active.
For CPU inference, replace `cuda:0` with `cpu`.

```bash
# Node selection only
SLICES=data/Email/time_slices/step_302400_window_604800
CHECKPOINT=models/Email/Ours/best.pt
python -m community.ours query 413 7 128 --slices-dir "$SLICES" \
  --checkpoint "$CHECKPOINT" --device cuda:0

# Complete Ours community: selected nodes and generated edges
python -m community.generated_edges 413 7 128 --slices-dir "$SLICES" \
  --checkpoint "$CHECKPOINT" --device cuda:0
```

Ours caches compatible historical streaming state automatically at the first
requested time. For other datasets, supply `--slices-dir` and a matching
checkpoint. Batch training stores checkpoints under `results/`.

## Evaluate

The unified evaluator needs only the prepared dataset name and method. It
looks for weights in `models/<dataset>/<method>/` and completed training
runs under `results/`. Interrupted
baseline weights are excluded from automatic selection. Baseline jobs must use the
70/15/15 split. Missing models are skipped, not scored as zero.

```bash
python scripts/evaluate_communities.py Email Ours
python scripts/evaluate_communities.py Email Zebra

# Resolve the checkpoint and cohort without running queries
python scripts/evaluate_communities.py Email EAGLE --describe

# Small verification run
python scripts/evaluate_communities.py Email GMixer --max-samples 2

# Use only validation targets (Email: 105..128) to select Ours configurations
python scripts/evaluate_communities.py Email Ours --split validation
```

Without overrides, all methods read the persisted shared community samples,
select `t >= floor(0.85*N)`, and discard empty ground truth **before** querying.
Queries run in the same `t, k, q` order. Nothing regenerates or overwrites the
test sample pickle. Validation uses a separate cached cohort for its own window.
`--max-samples` and `--start-t` select subsets within the chosen split and must match
across methods; compare the output `query_set_sha256` before comparing scores.
`planned_query_set_sha256` identifies the requested cohort, whereas
`query_set_sha256` identifies only the queries actually completed.

Each run creates a new directory under
`outputs/community_evaluations/<dataset>/<method>/`, or use `--output-dir`.
Each run writes `summary.json`, containing overall and per-K mean
node F1, node Jaccard, edge F1, edge Jaccard, and query time in seconds. It also
records `offline_training_s` from the selected checkpoint's training record,
and `mean_snapshot_update_s` averaged over completed snapshot updates.
The plan is in `planned_queries.json` and completed records are appended to
`queries.jsonl` and `snapshot_updates.jsonl`. Predicted node and edge sets are
not saved. GPU memory is sampled from the evaluation process every 30 seconds,
with separate observed peaks for initialization and online evaluation. Missing
samples are reported as null, not zero. Missing models and K values without valid
samples are explicitly marked and are not scored as zero. A failed evaluation
retains a partial summary and is marked `failed`, not a complete benchmark.

Each dataset/method evaluation has an **8-hour wall-time limit**, including
initialization and snapshot maintenance (`--timeout-seconds`, default `28800`).
At the limit, incomplete operations and remaining samples are excluded. The
summary is marked `timed_out` with `truncated: true`; query means use completed
queries and maintenance means use completed updates. K values without completed
queries remain `no_samples`. If the worker is stopped before writing the final
summary, the batch runner rebuilds it from completed records.
Time-limited results can cover different query prefixes across methods.

After maintaining snapshot `t`, the query timer starts with `(q,k,t)` and ends
after the final community node **and edge** sets are materialized. It includes
query-dependent preparation, inference, search, and edge construction.
For each baseline, the first query needing a historical edge at `t` pays
for its prediction. Later queries at the same `t` reuse that score, including
scores below the cutoff. Advancing to another snapshot clears the scores.
Community recovery still runs independently for each query. Calibration and
full-graph scoring do not share this cache.
Snapshot maintenance is timed separately, once per consecutive snapshot from
`start_t` to the end of the selected split, including snapshots without queries.
Its input is the
shared snapshot topology in memory. Coreness is computed inside the timer for
all methods. Ours uses the same CSR adjacency to compute h-index levels and
neighborhood distributions, and updates its history graph, T-PPR, TCS, and
shared features. Baselines compute the observed k-core components needed for
historical candidates, and update those indexes and their frozen model state.
Both timers synchronize CUDA at their boundaries and exclude common topology
preparation, metrics, and output writes. Do not mix these timings with previous
protocols that reused precomputed coreness or components.
Model loading is recorded as `load_s`; kernel warmup and history replay through
`start_t-1` are recorded as `history_initialization_s`. With `--max-samples`,
maintenance ends at the last selected query's snapshot. Query means weight each completed
query equally; maintenance means weight each completed snapshot equally.
Use `--snapshot-updates-only` to skip queries and save each completed update to
`snapshot_updates.json`; in that mode `--max-samples` limits snapshots instead.

Training time uses the selected checkpoint's task timestamps.
Missing timestamps produce `null` with an explanation.

The default device is `cuda:0` when available, otherwise CPU; `--device` can
override it. Formal baselines require a matching
`calibration.json` next to the checkpoint. Use `--calibrate` for a single
model, or `--threshold` for a diagnostic override. EAGLE always needs
its calibrated lambda, even with a threshold override.

Evaluation checks checkpoint and split metadata and keeps fingerprints for
calibration, caches, and comparable query sets. It does not checksum every
replayed snapshot or rescan Zebra's replay files before loading them. Run
`sha256sum --strict -c SHA256SUMS` from `models/` for a manual catalog check.

Use `python -m scripts.evaluate_communities Email Ours` for Ours evaluation.
This replaces `community.ours eval`. Single-query commands remain available
for inspecting BFS nodes and generated edges; their diagnostic timings are
not the unified end-to-end query timing defined above.

### Full-Graph Link Prediction

`--full-graph-edge-f1` evaluates the link-prediction baselines over
consecutive test snapshots. For each `t`, it scores every unordered pair of
nodes observed through `t` exactly once, including pairs with no historical
edge. The reference set is all unique non-self-loop edges in `t+1`. Edges
with a previously unseen endpoint count as false negatives. A pair appearing
at a different time is a separate prediction.

The summary records the pair count, predicted edge count, truth edge count,
overlap and F1 for each completed snapshot. `overall.mean_full_graph_edge_f1`
weights completed snapshots equally. `--max-samples` limits the number of
snapshots in this mode. Scoring uses bounded batches and the number of pairs
per snapshot grows quadratically with the number of observed nodes.

```bash
python scripts/evaluate_communities.py Email EAGLE --full-graph-edge-f1 --max-samples 1
python scripts/evaluate_communities_batch.py --full-graph-edge-f1 --dry-run
```

### Two-Stage Baseline F1 Evaluation

To test with existing validation thresholds and EAGLE's calibrated lambda
without refitting, use `python -m scripts.evaluate_baselines_two_stage --datasets Email --use-calibration --device cuda:0`.

```bash
python scripts/evaluate_baselines_two_stage.py --dry-run

nohup python -u scripts/evaluate_baselines_two_stage.py \
    --output-dir outputs/community_evaluations/tuned-baselines \
    > tuned-baselines.nohup.log 2>&1 < /dev/null &
```

For `snapshot_70_15_15_v1`, validation targets range from `train_end_t+1`
through `fit_end_t`; test targets begin at `fit_end_t+1`. The first stage
calibrates on identical seed-42 validation pairs, up to 1,000 per class per
snapshot (skip snapshots without both classes). It maximizes mean snapshot
edge F1 across distinct observed cutoffs, preferring larger cutoffs on ties.
EAGLE tries lambda 0.001, 0.01, 0.1, 1, 10 and 100, preferring smaller
lambda on ties. Hybrid scores are not probabilities. Only the frozen cutoff
is evaluated on sampled test edges and then on community queries.

Each stage has a three-hour wall-time budget, including startup and shutdown.
Incomplete validation never supplies a threshold. A timed-out community stage reports metrics over
completed queries. The batch updates `thresholds.csv`, `comparison.csv`, and
`summary.json` after each stage. Both CSVs use the canonical `dataset` and
`method` names and mark missing checkpoints. Worker summaries and
logs are under `<dataset>/<method>/<stage>/`.

Use `--datasets` and `--methods` to run a subset. To resume into a new output
directory, pass `--resume-from <previous-run-directory>` with the same
evaluation options. The new run reuses compatible results by referencing the
original stage summaries and restarts failed or interrupted stages.

### Serial Batch Evaluation

```bash
# Inspect all eight formal datasets and seven methods without running queries
python scripts/evaluate_communities_batch.py --dry-run

# Run every available model, one evaluator subprocess at a time on GPU
python scripts/evaluate_communities_batch.py

# Continue in a new output directory, restarting unfinished jobs from query one
python scripts/evaluate_communities_batch.py --resume-from outputs/community_evaluations/batches/<previous-run>
```

The batch reuses checkpoint discovery from `evaluate_communities.py` and skips
missing models. Each evaluation
finishes before the next starts; failures are recorded and do not stop the
remaining jobs or trigger retries.
Each worker runs in an isolated process group. At the 6-hour limit, the
supervisor requests a partial summary, allows up to 10 seconds for shutdown,
then kills any remaining descendants before starting the next job. A
`timed_out` evaluation is terminal and is not retried automatically.

Results go to a new `outputs/community_evaluations/batches/<run>/` directory,
or a new/empty `--output-dir`. The batch `summary.json` tracks job statuses
and includes each evaluation's summary; individual summaries live at
`<dataset>/<method>/summary.json`, and diagnostic logs at
`logs/<dataset>__<method>.log`. No per-query result files are produced.
`--datasets` and `--methods` can select a subset. Device, thread, seed,
threshold, batch-size, start-t, max-samples, and timeout-seconds overrides are forwarded
consistently to every evaluation. The default device is `cuda:0`.
`--resume-from` reuses existing `complete`, `no_samples`, and `timed_out`
summaries only when they carry the current `metrics_protocol`; unfinished or
older-protocol jobs start fresh in the new batch. Original results stay intact.
The query scope, threshold, and seed must match the previous batch. Compatible
completed evaluations are retained even if they exceeded the new time limit.

Retired baseline sources are stored separately in
[the archive](archive/legacy_baselines/README.md). They are not selectable
from the training or evaluation commands.
