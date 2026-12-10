"""Common model interface, so the walk-forward backtest and the weekly log treat every model the same way.

Models project a stat line (one column per stat in src.scoring.STATS). Fantasy points are always
derived from that line with src.scoring, never predicted directly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import polars as pl

from src.scoring import DEFAULT_FORMAT, STATS, fantasy_points


class StatModel(ABC):
    name: str = "model"
    needs_training: bool = False  # True: fit() gets past (features + actual__<stat>) rows, as in the backtest

    def fit(self, train: pl.DataFrame) -> "StatModel":
        """train holds only rows strictly before the prediction week (enforced by the backtest)."""
        return self

    @abstractmethod
    def predict_stats(self, test: pl.DataFrame) -> pl.DataFrame:
        """One row per test row, one column per stat in src.scoring.STATS."""

    def predict(self, test: pl.DataFrame, fmt: str = DEFAULT_FORMAT) -> pl.DataFrame:
        """Projected stat line plus fantasy points in `fmt`, as column `fp`."""
        stats = self.predict_stats(test)
        missing = set(STATS) - set(stats.columns)
        if missing:
            raise ValueError(f"{self.name} did not project {sorted(missing)}")
        return stats.with_columns(fantasy_points(fmt, projected=True).alias("fp"))
