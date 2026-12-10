"""Baselines every later model has to beat. They need no fitting; they read point-in-time features."""
from __future__ import annotations

import polars as pl

from src.models.base import Model


class LastN(Model):
    """Mean of the player's last N games."""

    def __init__(self, n: int = 3, target: str = "fp_ppr"):
        self.n, self.target = n, target
        self.name = f"last{n}"

    def predict(self, test: pl.DataFrame) -> pl.Series:
        return test[f"last{self.n}_{self.target}"]


class SeasonToDate(Model):
    """Mean of this season's games. Before the player's first game of the season, falls back to last
    season's mean, then to their last-5 mean (so week 1 still gets a prediction)."""

    name = "season_avg"

    def __init__(self, target: str = "fp_ppr"):
        self.target = target

    def predict(self, test: pl.DataFrame) -> pl.Series:
        t = self.target
        return test.select(
            pl.coalesce(f"season_avg_{t}", f"prev_season_avg_{t}", f"last5_{t}")
        ).to_series()
