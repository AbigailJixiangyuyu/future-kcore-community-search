"""Public experiment names, independent of the training and evaluation CLIs."""

AUTHOR_MODELS = ("tgat", "tgn", "graphmixer", "dygformer")
FORMAL = AUTHOR_MODELS + ("eagle_hybrid", "tfwaveformer")
LEGACY = ("eagle", "zebra", "swift", "prism")
AVAILABLE = FORMAL + LEGACY
