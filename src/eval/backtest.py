"""Walk-forward backtest: for each target week W, fit on rows with key < W, predict W, score, roll forward.

Evaluation universe for week W: players who played in week W and had at least one prior game.
Conditioning on "played" is the standard way to evaluate per-game projections, but it's
optimistic. Real weekly predictions also have to handle availability (inactives, injuries),
which the live prediction log captures.
"""
from __future__ import annotations

import logging

import polars as pl

from src.features.asof import key_expr, week_key
from src.features.context import ContextData, context_features
from src.features.data import regular_season_weeks
from src.features.player_averages import player_features
from src.models.base import StatModel
from src.scoring import DEFAULT_FORMAT, STATS

log = logging.getLogger(__name__)

ID_COLS = ["season", "week", "player_id", "player_name", "fantasy_pos", "team", "opponent"]


def make_dataset(pg: pl.DataFrame, targets: list[tuple[int, int]], fmt: str = DEFAULT_FORMAT,
                 ctx: ContextData | None = None) -> pl.DataFrame:
    """Point-in-time features joined to what actually happened in the target week
    (columns actual__<stat> and actual). With ctx, also the context features
    (src.features.context) that the context model uses."""
    feats = player_features(pg, targets)
    t = pl.DataFrame(targets, schema=["season", "week"], orient="row").with_columns(pl.col("season", "week").cast(pl.Int32))
    outcomes = pg.filter(pl.col("game_type") == "REG").join(t, on=["season", "week"]).select(
        *ID_COLS, *[pl.col(s).alias(f"actual__{s}") for s in STATS], pl.col(f"fp_{fmt}").alias("actual"),
    )
    out = outcomes.join(feats, on=["season", "week", "player_id"], how="inner")
    if ctx is not None:
        out = out.join(context_features(pg, out.select("season", "week", "player_id", "team", "fantasy_pos"), ctx),
                       on=["season", "week", "player_id"], how="left")
    return out


def walk_forward(
    data: pl.DataFrame, models: list[StatModel], targets: list[tuple[int, int]], fmt: str = DEFAULT_FORMAT
) -> pl.DataFrame:
    """Long predictions: model, ID_COLS, pred (fp), actual, pred__<stat>, actual__<stat>."""
    data = data.with_columns(key_expr().alias("_key"))
    actual_cols = ["actual"] + [c for c in data.columns if c.startswith("actual__")]
    preds = []
    for season, week in targets:
        k = week_key(season, week)
        train = data.filter(pl.col("_key") < k)
        test = data.filter(pl.col("_key") == k)
        if test.height == 0:
            continue
        for m in models:
            m.fit(train)
            p = m.predict(test, fmt)
            preds.append(pl.concat([
                test.select(*ID_COLS, *actual_cols).with_columns(pl.lit(m.name).alias("model")),
                p.select(pl.col("fp").alias("pred"), *[pl.col(s).alias(f"pred__{s}") for s in STATS]),
            ], how="horizontal"))
    out = pl.concat(preds, how="diagonal_relaxed")
    # A model that can't predict some rows (null) would get scored on an easier subset. Score every
    # model on the rows that all models predicted.
    ok = out.group_by("season", "week", "player_id").agg(pl.col("pred").is_not_null().all().alias("_ok"))
    dropped = ok.filter(~pl.col("_ok")).height
    if dropped:
        log.info("dropping %s player-weeks where some model had no prediction", dropped)
    return out.join(ok.filter("_ok").drop("_ok"), on=["season", "week", "player_id"])


def default_targets(pg: pl.DataFrame, start_season: int = 2019) -> list[tuple[int, int]]:
    return regular_season_weeks(pg, start_season)
