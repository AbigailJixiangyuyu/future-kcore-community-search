"""Public experiment names, independent of the training and evaluation CLIs."""

AUTHOR_MODELS = ("tgat", "tgn", "graphmixer", "dygformer")
FORMAL = AUTHOR_MODELS + ("eagle_hybrid", "tfwaveformer")

# Display only: commands, checkpoints and result keys use the stable method IDs.
DISPLAY_NAMES = {
    "ours": "Ours",
    "dygformer": "DyGFormer (DyG)",
    "tfwaveformer": "TFWaveFormer (TFWave)",
    "tgn": "TGN",
    "graphmixer": "GraphMixer (GMixer)",
    "tgat": "TGAT",
    "eagle_hybrid": "EAGLE",
}
