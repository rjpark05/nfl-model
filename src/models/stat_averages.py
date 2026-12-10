"""Average-based stat projections: project each stat from its average, then score the line.

These are the baselines every later model has to beat. Later models plug into the same
StatModel interface, so the backtest and the weekly log treat them all the same way.
"""
from __future__ import annotations

import polars as pl

from src.features.player_averages import METHODS
from src.models.base import StatModel
from src.scoring import STATS


class StatAverage(StatModel):
    """Projects every stat with one averaging method from src.features.player_averages."""

    def __init__(self, method: str = "shrunk"):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        self.method = method
        self.name = f"avg_{method}"

    def predict_stats(self, test: pl.DataFrame) -> pl.DataFrame:
        return test.select(pl.col(f"{self.method}__{s}").alias(s) for s in STATS)


def all_average_models() -> list[StatModel]:
    return [StatAverage(m) for m in METHODS]
