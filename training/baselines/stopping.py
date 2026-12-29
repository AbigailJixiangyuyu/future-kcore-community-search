"""Opt-in stopping policy for the 48-hour baseline supplement."""
import json
import math
import os
from pathlib import Path
import time

PATIENCE = 4
DELTA = {"ap": 0.0001, "loss": 0.001}
PROGRESS_ENV = "KCORE_SUPPLEMENT_PROGRESS"


class Stopping:
    """Track strict best separately from cumulative progress. Epochs are one-based."""

    def __init__(self, metric, patience, delta=0., progress=None):
        self.metric = metric
        self.patience = patience
        self.delta = delta
        self.progress = progress
        self.best = self.reference = None
        self.epoch = self.best_epoch = self.stale = 0
        self.start = self.last = time.monotonic()

    @classmethod
    def configured(cls, metric, patience):
        path = os.environ.get(PROGRESS_ENV)
        if path:
            return cls(metric, PATIENCE, DELTA[metric], Path(path))
        return cls(metric, patience)

    def update(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("non-finite validation metric")
        self.value = value
        self.epoch += 1
        sign = 1 if self.metric == "ap" else -1
        improved = self.best is None or sign * (value - self.best) > 0
        if improved:
            self.best, self.best_epoch = value, self.epoch
        if self.reference is None:
            self.reference = value
        else:
            gain = sign * (value - self.reference)
            threshold = self.delta if sign == 1 else abs(self.reference) * self.delta
            if gain > 0 and (gain >= threshold or math.isclose(gain, threshold, rel_tol=1e-12)):
                self.reference, self.stale = value, 0
            else:
                self.stale += 1
        return improved

    def finish_epoch(self):
        """Publish only after any improved checkpoint has been committed."""
        stop = self.stale >= self.patience
        if self.progress:
            now = time.monotonic()
            record = dict(completed_epochs=self.epoch, best_epoch=self.best_epoch,
                          metric=self.metric, value=self.value, best=self.best,
                          reference=self.reference, stale=self.stale, early_stop=stop,
                          patience=self.patience, delta=self.delta,
                          epoch_s=now-self.last, mean_epoch_s=(now-self.start)/self.epoch)
            self.last = now
            tmp = self.progress.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
            tmp.replace(self.progress)
            print("validation", json.dumps(record), flush=True)
        return stop
