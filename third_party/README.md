# Baseline Sources

These directories contain the code used for the link-prediction baselines
in this repository. The root-level `methods/` adapters connect the models to
the shared snapshot cache; `community/evaluation.py` supplies the common query and
evaluation protocol. Source directories retain their original internal import
layout except for the TGN, Zebra and DyGFormer import adjustments described below.

| Baseline | Included implementation | Local adaptations |
| --- | --- | --- |
| Zebra | `Zebra/{model,modules,utils,evaluation,inference.py}` | Package-relative imports, streaming snapshot replay and validation-only selection in `training/baselines/zebra.py` |
| TGAT (historical only) | `TGAT/module.py` (`TGAN`) | Unmodified author model; snapshot adapter in `methods/tgat.py` |
| TGN | `TGN/{model,modules,utils}` (`TGN`) | Package-relative imports only; snapshot adapter in `methods/tgn.py` |
| GraphMixer (GMixer) | `GraphMixer/model.py` (`Mixer_per_node`) | Standalone author model, sparse one-hop inputs and equivalent pairwise decoder in `methods/graphmixer.py` |
| DyGFormer (DyG) | `DyGFormer/models/{DyGFormer,modules}.py` | Relative import and project sampler; joint pair adapter in `methods/dygformer.py` |
| EAGLE | EAGLE Time and `tppr_node_finder` | `paper_hybrid`: Eq. (11) in snapshot units, no global recency normalization |
| TFWaveFormer (TFWave) | `TFWaveFormer/models/{TFWaveFormer,modules}.py` and `snapshot_inference.py` | Snapshot training and inference |

Zebra: `LuckyLYM/Zebra` (`da10931` with local changes, restored from
`archive/legacy_baselines/third_party/Zebra`). Uses Numba, pandas and scikit-learn.
The adapter saves learned weights only and reconstructs memory from observed events.

TGAT: `StatsDLMathsRecomSys/Inductive-representation-learning-on-temporal-graphs`
at `66b2ccdd6d466f342900d8837c21224a49eda7e5`. The upstream archive has no
license file. TGN: `twitter-research/tgn` at
`d55bbe678acabb9fc3879c408fd1f2e15919667c` (see `TGN/LICENSE`).
Both are from the authors' GitHub archives.

GraphMixer: `CongWeilin/GraphMixer` at `c84f1e0bee4eed848872a966b8166d741e240713`.
Use the latest 20 one-hop events on MOOC, 10 otherwise, 50 Mixer slots,
100 channels, one layer. Structure uses the most recent 2,000 observed
interactions, deduplicated before row normalization. No edge attributes.
DyGFormer: `yule-BUAA/DyGLib` at `3aacc36b94b8d2d8293d70a74fdf6d39089b4163`.
Use zero 172-dimensional attributes, two layers and two heads. Length/patch
is 256/8 for MOOC, 64/2 for Reddit, 512/16 for LastFM, 32/1 otherwise.
Batch by endpoint patch counts and vectorize only dictionary counting, not
the learned co-occurrence encoder. Do not use DyGLib's GraphMixer.

EAGLE keeps alpha 0.9, beta 0.8, structure top-k 100, time top-k 15,
100 channels and one layer. Missing time intervals use the largest observed
interval in the current top-k histories. The weight is the sum of both
endpoints' exp(-mean interval), scaled by validation-selected lambda.
These are project snapshot adaptations, not event-level benchmark runs.

EAGLE and TFWaveFormer came from local working directories without Git
metadata or top-level licenses. Their exact upstream revisions are unknown.
See each model's `requirements.txt`; install a compatible PyTorch wheel
separately. The project adapters also use SciPy, scikit-learn and pandas.

Datasets, checkpoints, logs, temporary directories and compiled extensions are
excluded from Git. Copying model code does not bundle training data or model
weights. Before publicly redistributing these sources, verify each upstream
project's redistribution terms and preserve its required attribution.
