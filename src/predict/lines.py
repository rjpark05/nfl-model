"""Model projections next to sportsbook player props.

For each prop (player, stat, book): the line, the book's no-vig probability of the over, the model's
projection of that stat, and the model's probability of the over (src.eval.uncertainty.prob_over,
from the model's own past misses). `edge` = model P(over) - book P(over).

Once the games are played, score_lines grades both against what happened: the error of the line vs
the error of the model, and how often the model's lean (over or under the line) was right.
"""
from __future__ import annotations

import re
import unicodedata

import polars as pl

from src.eval.uncertainty import prob_over

SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm_name(s: str | None) -> str | None:
    if s is None:
        return None
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = SUFFIX.sub("", re.sub(r"[.'\-]", "", s))
    return re.sub(r"\s+", " ", s).strip()


def implied(price: pl.Expr) -> pl.Expr:
    return pl.when(price > 0).then(100 / (price + 100)).otherwise(-price / (-price + 100))


def book_lines(props: pl.DataFrame) -> pl.DataFrame:
    """One row per (event, book, player, stat): line, over/under prices, no-vig P(over)."""
    p = props.filter(pl.col("stat").is_not_null() & pl.col("side").is_in(["Over", "Under"]))
    w = p.pivot(on="side", index=["event_id", "home_team", "away_team", "commence_time", "bookmaker", "book",
                                  "stat", "player_name", "point"], values="price", aggregate_function="first")
    for c in ("Over", "Under"):
        if c not in w.columns:
            w = w.with_columns(pl.lit(None, pl.Int64).alias(c))
    io, iu = implied(pl.col("over_price")), implied(pl.col("under_price"))
    return w.rename({"Over": "over_price", "Under": "under_price", "point": "line"}).with_columns(
        (io / (io + iu)).alias("book_p_over"),
        pl.col("player_name").map_elements(norm_name, return_dtype=pl.Utf8).alias("_name"))


def compare(log: pl.DataFrame, props: pl.DataFrame, resid: pl.DataFrame | None, model: str) -> pl.DataFrame:
    """Props joined to one model's projections (matched on name and team)."""
    from src.scoring import STATS
    lines = book_lines(props)
    proj = (log.filter(pl.col("model") == model)
            .select("player_id", "player_name", "fantasy_pos", "team", "opponent", "injury_status", *STATS)
            .unpivot(index=["player_id", "player_name", "fantasy_pos", "team", "opponent", "injury_status"],
                     variable_name="stat", value_name="model_proj")
            .with_columns(pl.col("player_name").map_elements(norm_name, return_dtype=pl.Utf8).alias("_name")))
    j = (lines.join(proj, on=["_name", "stat"], how="inner", suffix="_log")
         .filter((pl.col("team") == pl.col("home_team")) | (pl.col("team") == pl.col("away_team"))))
    if resid is not None and j.height:
        j = j.with_columns(pl.struct("fantasy_pos", "stat", "model_proj", "line").map_elements(
            lambda r: prob_over(resid, r["fantasy_pos"], r["stat"], r["model_proj"], r["line"]),
            return_dtype=pl.Float64).alias("model_p_over"))
    else:
        j = j.with_columns(pl.lit(None, pl.Float64).alias("model_p_over"))
    return j.with_columns(
        (pl.col("model_proj") - pl.col("line")).alias("diff"),
        (pl.col("model_p_over") - pl.col("book_p_over")).alias("edge"),
    ).select("player_id", pl.col("player_name_log").alias("player_name"), "fantasy_pos", "team", "opponent",
             "injury_status", "stat", "book", "line", "over_price", "under_price", "book_p_over", "model_proj",
             "diff", "model_p_over", "edge", "commence_time")


def score_lines(cmp: pl.DataFrame, actual: pl.DataFrame) -> pl.DataFrame:
    """cmp: compare() output; actual: player_id + one column per stat. Adds actual, errors and whether
    the model's lean was right (pushes, actual == line, are left out of lean_correct)."""
    a = actual.unpivot(index="player_id", variable_name="stat", value_name="actual")
    j = cmp.join(a, on=["player_id", "stat"], how="inner")
    return j.with_columns(
        (pl.col("actual") - pl.col("line")).abs().alias("line_abs_err"),
        (pl.col("actual") - pl.col("model_proj")).abs().alias("model_abs_err"),
        pl.when(pl.col("actual") == pl.col("line")).then(None)
        .otherwise((pl.col("diff") > 0) == (pl.col("actual") > pl.col("line"))).alias("lean_correct"),
    )
