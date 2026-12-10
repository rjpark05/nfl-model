"""The single point-in-time mechanism. All feature code goes through here.

A feature function has this signature:

    feature_fn(history: pl.DataFrame, season: int, week: int) -> pl.DataFrame   # one row per entity

It only ever receives `history` already cut by `as_of` to games strictly before (season, week).
So no matter how it's written, it can't see the target week or anything after it.
`build_point_in_time` calls it once per target week and stamps the output with that week.

Ordering uses key = season * 100 + week. That puts a season's postseason (weeks 19-22) before the
next season's week 1, which is chronologically correct.
"""
from __future__ import annotations

from typing import Callable, Iterable

import polars as pl

FeatureFn = Callable[[pl.DataFrame, int, int], pl.DataFrame]


class LeakageError(AssertionError):
    pass


def week_key(season: int, week: int) -> int:
    return season * 100 + week


def key_expr() -> pl.Expr:
    return pl.col("season") * 100 + pl.col("week")


def as_of(df: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
    """Rows strictly before (season, week)."""
    return df.filter(key_expr() < week_key(season, week))


def build_point_in_time(
    history: pl.DataFrame,
    targets: Iterable[tuple[int, int]],
    feature_fn: FeatureFn,
    entity: str = "player_id",
) -> pl.DataFrame:
    """Run feature_fn as of each target (season, week) and stack the results.

    Output columns: season, week, <entity>, plus the feature columns. The season and week columns
    are the target week the features are for, not the week of the underlying data.
    """
    out = []
    for season, week in sorted(set(targets)):
        hist = as_of(history, season, week)
        if hist.height and int(hist.select(key_expr().max()).item()) >= week_key(season, week):
            raise LeakageError(f"history for {season}-{week} contains rows on or after the target")
        feats = feature_fn(hist, season, week)
        if feats.height == 0:
            continue
        if feats[entity].is_duplicated().any():
            raise ValueError(f"feature_fn returned duplicate {entity} rows for {season}-{week}")
        out.append(
            feats.drop([c for c in ("season", "week") if c in feats.columns]).with_columns(
                pl.lit(season, pl.Int32).alias("season"), pl.lit(week, pl.Int32).alias("week")
            )
        )
    if not out:
        return pl.DataFrame()
    df = pl.concat(out, how="diagonal_relaxed")
    return df.select("season", "week", entity, pl.exclude("season", "week", entity))
