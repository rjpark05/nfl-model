"""Metrics. Fantasy points are scored within each position-week, then averaged:

- MAE: mean absolute error in fantasy points
- spearman: rank correlation between predicted and actual within the position-week
- top-N hit rate: share of the model's top N at a position who finished in the actual top N
  (N = 12 for QB and TE, 24 for RB and WR, roughly a 12-team league's starters)

Each projected stat is also scored by MAE and bias, per position (stat_errors).
"""
from __future__ import annotations

import polars as pl

TOP_N = {"QB": 12, "RB": 24, "WR": 24, "TE": 12}


def position_week_metrics(df: pl.DataFrame, pred: str = "pred", actual: str = "actual") -> pl.DataFrame:
    """df: one row per player for a set of position-weeks, with model, season, week, fantasy_pos, pred, actual.
    Returns one row per (model, season, week, fantasy_pos)."""
    keys = ["model", "season", "week", "fantasy_pos"]
    n = pl.col("fantasy_pos").replace_strict(TOP_N, default=24)
    ranked = df.with_columns(
        pl.col(pred).rank("ordinal", descending=True).over(keys).alias("_pr"),
        pl.col(actual).rank("ordinal", descending=True).over(keys).alias("_ar"),
        n.alias("_n"),
    )
    return ranked.group_by(keys).agg(
        pl.len().alias("n_players"),
        (pl.col(pred) - pl.col(actual)).abs().mean().alias("mae"),
        pl.corr(pred, actual, method="spearman").alias("spearman"),
        (((pl.col("_pr") <= pl.col("_n")) & (pl.col("_ar") <= pl.col("_n"))).sum() / pl.col("_n").first()).alias("top_n_hit"),
    )


def summarize(pw: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    by = ["model"] + (by or [])
    return (
        pw.group_by(by)
        .agg(
            pl.len().alias("position_weeks"),
            pl.col("mae").mean().round(3),
            pl.col("spearman").mean().round(3),
            pl.col("top_n_hit").mean().round(3),
        )
        .sort(by)
    )


# The stats that matter for each position (others are near zero and would dilute the comparison).
RELEVANT_STATS = {
    "QB": ("attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
           "carries", "rushing_yards", "rushing_tds"),
    "RB": ("carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds"),
    "WR": ("targets", "receptions", "receiving_yards", "receiving_tds"),
    "TE": ("targets", "receptions", "receiving_yards", "receiving_tds"),
}


def stat_errors(preds: pl.DataFrame) -> pl.DataFrame:
    """MAE and bias (mean of pred - actual) for each model, position, and relevant stat."""
    frames = []
    for pos, stats in RELEVANT_STATS.items():
        p = preds.filter(pl.col("fantasy_pos") == pos)
        for s in stats:
            err = pl.col(f"pred__{s}") - pl.col(f"actual__{s}")
            frames.append(p.group_by("model").agg(
                pl.lit(pos).alias("fantasy_pos"), pl.lit(s).alias("stat"),
                pl.col(f"actual__{s}").mean().round(2).alias("actual_mean"),
                err.abs().mean().round(3).alias("mae"), err.mean().round(3).alias("bias"),
            ))
    return pl.concat(frames).sort("fantasy_pos", "stat", "model")
