"""Shared chronological boundaries for snapshot community comparisons."""


CURRENT_SPLIT = "snapshot_70_15_15_v1"


def test_start_t(snapshot_count):
    """Start of the shared query pool, including validation and test times."""
    if snapshot_count < 4:
        raise ValueError("at least four snapshots are required for train/val/test")
    return int(snapshot_count * 0.7)


def training_boundaries(snapshot_count):
    """Inclusive train and validation target indices, respectively."""
    train_end, fit_end = test_start_t(snapshot_count) - 1, int(snapshot_count * 0.85)
    if not 1 <= train_end < fit_end < snapshot_count - 1:
        raise ValueError("not enough snapshots for nonempty train/val/test splits")
    return train_end, fit_end
