"""Walk-forward backtest: for each target week W, fit on rows with key < W, predict W, score, roll forward.

Evaluation universe for week W: players who played in week W and had at least one prior game.
Conditioning on "played" is the standard way to evaluate per-game projections, but it's
optimistic. A real weekly prediction also has to handle availability (inactives, injuries), which
will be modeled separately and scored in the live prediction log.
"""
from __future__ import annotations

import logging

import polars as pl

from src.features.asof import build_point_in_time, key_expr, week_key
from src.features.baseline_features import baseline_state
from src.features.data import regular_season_weeks
from src.models.base import Model

log = logging.getLogger(__name__)


def make_dataset(pg: pl.DataFrame, targets: list[tuple[int, int]], target: str = "fp_ppr") -> pl.DataFrame:
    """Point-in-time features joined to the actual outcome of the target week."""
    feats = build_point_in_time(pg, targets, baseline_state(target))
    outcomes = pg.filter(pl.col("game_type") == "REG").select(
        "season", "week", "player_id", "player_name", "fantasy_pos", "team", "opponent", "game_id",
        pl.col(target).alias("actual"),
    )
    return outcomes.join(feats, on=["season", "week", "player_id"], how="inner").filter(pl.col("games_total") > 0)


def walk_forward(
    data: pl.DataFrame, models: list[Model], targets: list[tuple[int, int]]
) -> pl.DataFrame:
    """Returns long predictions: model, season, week, player_id, fantasy_pos, pred, actual."""
    data = data.with_columns(key_expr().alias("_key"))
    preds = []
    for season, week in targets:
        k = week_key(season, week)
        train = data.filter(pl.col("_key") < k)
        test = data.filter(pl.col("_key") == k)
        if test.height == 0:
            continue
        for m in models:
            m.fit(train)
            p = m.predict(test)
            preds.append(
                test.select("season", "week", "player_id", "player_name", "fantasy_pos", "actual")
                .with_columns(pl.Series("pred", p, dtype=pl.Float64), pl.lit(m.name).alias("model"))
            )
    out = pl.concat(preds)
    # A model that can't predict a row (null) would get scored on an easier subset. Score every model
    # on the rows that all models predicted.
    complete = out.group_by("season", "week", "player_id").agg(pl.col("pred").is_not_null().all().alias("_ok"))
    dropped = complete.filter(~pl.col("_ok")).height
    if dropped:
        log.info("dropping %s player-weeks where some model had no prediction", dropped)
    return out.join(complete.filter("_ok").drop("_ok"), on=["season", "week", "player_id"])


def default_targets(pg: pl.DataFrame, start_season: int = 2019) -> list[tuple[int, int]]:
    return regular_season_weeks(pg, start_season)
