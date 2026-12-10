"""Common interface for every model, so the walk-forward backtest can treat them all the same way."""
from __future__ import annotations

from abc import ABC, abstractmethod

import polars as pl


class Model(ABC):
    name: str = "model"

    def fit(self, train: pl.DataFrame) -> "Model":
        """train holds only rows strictly before the prediction week (enforced by the backtest)."""
        return self

    @abstractmethod
    def predict(self, test: pl.DataFrame) -> pl.Series: ...
