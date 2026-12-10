"""Context model: one gradient-boosted model (LightGBM) per projected stat.

Inputs are the stat averages (src.features.player_averages) plus the context features
(src.features.context): role and last-5 trend, efficiency, team offense, opponent defense and what it
allows to the position, betting lines, venue and rest, and teammate availability.

* Each stat is learned only for the positions where it matters (src.eval.metrics.RELEVANT_STATS).
  Elsewhere (e.g. a WR's passing yards) and for rare stats (fumbles, two-point conversions) it uses the
  player's EWM average, like the baseline.
* Counting stats use a Poisson objective, yards use squared error.
* Trained only on rows before the prediction week (the backtest enforces this). Refits at the start of
  each season and every REFIT_EVERY weeks after that; in between it reuses the last fit, which only
  ever saw older weeks.
* explain() splits a prediction into feature-group contributions (TreeSHAP), used to show why a
  player's projection is where it is.
"""
from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import polars as pl

from src.eval.metrics import RELEVANT_STATS
from src.features.context import FEATURE_GROUPS
from src.features.player_averages import METHODS
from src.features.asof import key_expr
from src.models.base import StatModel
from src.scoring import STATS

log = logging.getLogger(__name__)

POS_CODE = {"QB": 0, "RB": 1, "WR": 2, "TE": 3}
COUNT_STATS = {"attempts", "completions", "passing_tds", "passing_interceptions", "carries", "rushing_tds",
               "targets", "receptions", "receiving_tds"}
LEARNED: dict[str, tuple[str, ...]] = {
    s: tuple(p for p, stats in RELEVANT_STATS.items() if s in stats)
    for s in STATS if any(s in stats for stats in RELEVANT_STATS.values())
}
# The volume stat that drives each position, used for the "why" breakdown
VOLUME_STAT = {"QB": "attempts", "RB": "carries", "WR": "targets", "TE": "targets"}
BASE_FEATURES = ["games_this_season", "games_total", "snap_share_l3", "target_share_l3", "pos_code"]
GROUP_OF = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
GROUP_OF.update({c: "Recent form" for c in BASE_FEATURES})

PARAMS = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=150, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7,
              deterministic=True, num_threads=4)
ROUNDS = 300


def feature_columns(df: pl.DataFrame) -> list[str]:
    avg = [c for c in df.columns if c.split("__")[0] in METHODS]
    ctx = [c for c in GROUP_OF if c in df.columns and c not in BASE_FEATURES]
    return avg + [c for c in BASE_FEATURES if c in df.columns or c == "pos_code"] + ctx


def group_of(col: str) -> str:
    return GROUP_OF.get(col, "Recent form")  # the <method>__<stat> averages


def _matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    d = df.with_columns(pl.col("fantasy_pos").replace_strict(POS_CODE, default=None).alias("pos_code"))
    return d.select(pl.col(c).cast(pl.Float64) for c in cols).to_numpy()


class ContextGBM(StatModel):
    needs_training = True

    def __init__(self, name: str = "gbm_context", refit_every: int = 4, rounds: int = ROUNDS):
        self.name = name
        self.refit_every = refit_every
        self.rounds = rounds
        self.boosters: dict[str, lgb.Booster] = {}
        self.cols: list[str] = []
        self._fit_at: tuple[int, int] | None = None

    def fit(self, train: pl.DataFrame | None) -> "ContextGBM":
        if train is None or train.height == 0:
            return self
        last = int(train.select(key_expr().max()).item())
        season, week = divmod(last, 100)
        if self._fit_at and self._fit_at[0] == season and week - self._fit_at[1] < self.refit_every:
            return self
        self.cols = feature_columns(train)
        for stat, positions in LEARNED.items():
            rows = train.filter(pl.col("fantasy_pos").is_in(positions) & pl.col(f"actual__{stat}").is_not_null())
            if rows.height < 500:
                continue
            obj = "poisson" if stat in COUNT_STATS else "regression"
            ds = lgb.Dataset(_matrix(rows, self.cols), rows[f"actual__{stat}"].to_numpy().astype(float),
                             feature_name=self.cols, free_raw_data=True)
            self.boosters[stat] = lgb.train({**PARAMS, "objective": obj}, ds, num_boost_round=self.rounds)
        self._fit_at = (season, week)
        log.debug("%s fit through %s wk%s on %s rows", self.name, season, week, train.height)
        return self

    def predict_stats(self, test: pl.DataFrame) -> pl.DataFrame:
        out = {s: test[f"ewm__{s}"].fill_null(0).to_numpy().astype(float).copy() for s in STATS}
        if self.boosters:
            X = _matrix(test, self.cols)
            pos = test["fantasy_pos"].to_numpy()
            for stat, b in self.boosters.items():
                m = np.isin(pos, LEARNED[stat])
                if m.any():
                    out[stat][m] = b.predict(X[m])
        for s in STATS:
            out[s] = np.clip(out[s], 0, None) if s != "rushing_yards" else out[s]
        out["completions"] = np.minimum(out["completions"], out["attempts"])
        out["receptions"] = np.minimum(out["receptions"], out["targets"])
        return pl.DataFrame(out)

    def explain(self, test: pl.DataFrame) -> pl.DataFrame:
        """For each row, the position's volume stat (QB attempts, RB carries, WR/TE targets): the
        projection and how much each feature group moved it, as a % change (Poisson models work on
        a log scale, so group contributions multiply). Columns: volume_stat, why_<group>."""
        groups = sorted(set(GROUP_OF.values()) | {"Recent form"})
        res = {f"why_{g}": np.full(test.height, np.nan) for g in groups}
        if not self.boosters:
            return pl.DataFrame(res).with_columns(pl.lit(None, pl.Utf8).alias("volume_stat"))
        X = _matrix(test, self.cols)
        pos = test["fantasy_pos"].to_numpy()
        idx = {g: [i for i, c in enumerate(self.cols) if group_of(c) == g] for g in groups}
        for p, stat in VOLUME_STAT.items():
            m = pos == p
            if not m.any() or stat not in self.boosters:
                continue
            contrib = self.boosters[stat].predict(X[m], pred_contrib=True)[:, :-1]  # last column = bias
            for g, cols in idx.items():
                res[f"why_{g}"][m] = np.expm1(contrib[:, cols].sum(axis=1)) if cols else 0.0
        return pl.DataFrame(res).with_columns(
            pl.Series("volume_stat", [VOLUME_STAT.get(p) for p in pos], dtype=pl.Utf8))

    def importance(self) -> pl.DataFrame:
        """Share of total gain by feature group, per stat."""
        rows = []
        for stat, b in self.boosters.items():
            gain = b.feature_importance("gain")
            tot = gain.sum() or 1.0
            for c, g in zip(self.cols, gain):
                rows.append((stat, group_of(c), c, float(g / tot)))
        return pl.DataFrame(rows, schema=["stat", "group", "feature", "gain_share"], orient="row")
