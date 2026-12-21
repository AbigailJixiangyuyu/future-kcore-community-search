"""Public experiment names, independent of the training and evaluation CLIs."""

AUTHOR_MODELS = ("tgn", "graphmixer", "dygformer")
FORMAL = ("zebra",) + AUTHOR_MODELS + ("eagle_hybrid", "tfwaveformer")

# Display only: commands, checkpoints and result keys use the stable method IDs.
DISPLAY_NAMES = {
    "ours": "Ours",
    "dygformer": "DyGFormer (DyG)",
    "tfwaveformer": "TFWaveFormer (TFWave)",
    "tgn": "TGN",
    "graphmixer": "GraphMixer (GMixer)",
    "tgat": "TGAT",  # Historical batch status only.
    "zebra": "Zebra",
    "eagle_hybrid": "EAGLE",
}
