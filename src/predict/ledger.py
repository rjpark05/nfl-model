"""A permanent record of the Sportsbook tab's picks, graded after the games.

make score adds each week's picks (every tier, so Strong can be compared with the rest) once the
games are played. A recorded week is frozen: later changes to the tier cut-offs or the model don't
rewrite it, so the record shows what the dashboard said at the time. Re-record a week with
make score RERECORD=1.

Each pick is a $100 stake at the price shown: profit is what it actually won or lost, ev is what the
model expected it to make (model chance x payout - chance of losing x 100). Over many weeks, actual
profit is the honest test; expected profit is what the model claimed.

Stored locally in data/processed/pick_ledger.parquet (not committed: it holds sportsbook prices).
"""
from __future__ import annotations

import datetime as dt

import polars as pl

from src.config import PROCESSED

LEDGER = PROCESSED / "pick_ledger.parquet"
STAKE = 100.0
KEEP = ["season", "week", "player_id", "player_name", "fantasy_pos", "team", "opponent", "stat", "side", "line",
        "book", "price", "model_proj", "model_p", "book_p", "edge", "ev", "tier", "commence_time",
        "actual", "won", "profit", "recorded_at", "code_version"]


def load(path=None) -> pl.DataFrame | None:
    path = path or LEDGER
    return pl.read_parquet(path) if path.exists() else None


def record_week(graded: pl.DataFrame, season: int, week: int, code_version: str, force: bool = False,
                path=None) -> tuple[pl.DataFrame, bool]:
    """Add a week's graded picks (score_picks output). Returns (ledger, recorded). A week already in
    the ledger is left as it was unless force."""
    path = path or LEDGER
    led = load(path)
    have = led is not None and led.filter((pl.col("season") == season) & (pl.col("week") == week)).height > 0
    if have and not force:
        return led, False
    new = graded.with_columns(
        pl.lit(season).cast(pl.Int32).alias("season"), pl.lit(week).cast(pl.Int32).alias("week"),
        pl.lit(dt.datetime.now(dt.timezone.utc)).alias("recorded_at"), pl.lit(code_version).alias("code_version"),
    ).select([c for c in KEEP if c in graded.columns or c in ("season", "week", "recorded_at", "code_version")])
    if led is not None:
        led = led.filter(~((pl.col("season") == season) & (pl.col("week") == week)))
        led = pl.concat([led, new], how="diagonal_relaxed")
    else:
        led = new
    led = led.sort("season", "week", "tier", "player_name", "stat")
    path.parent.mkdir(parents=True, exist_ok=True)
    led.write_parquet(path)
    return led, True


def _agg() -> list[pl.Expr]:
    return [
        pl.len().alias("picks"),
        pl.col("won").eq(True).sum().alias("wins"),
        pl.col("won").eq(False).sum().alias("losses"),
        pl.col("won").is_null().sum().alias("pushes"),
        (pl.len() * STAKE).alias("staked"),
        pl.col("profit").sum().alias("profit"),
        pl.col("ev").sum().alias("expected_profit"),
    ]


def _rates(df: pl.DataFrame) -> pl.DataFrame:
    decided = pl.col("wins") + pl.col("losses")
    return df.with_columns(
        pl.when(decided > 0).then(pl.col("wins") / decided).alias("win_rate"),
        (pl.col("profit") / pl.col("staked")).alias("roi"),
        (pl.col("expected_profit") / pl.col("staked")).alias("expected_roi"),
    )


def tally(led: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    """Record, profit and expected profit per group (default: per tier)."""
    by = by or ["tier"]
    return _rates(led.group_by(by).agg(_agg()))


def running(led: pl.DataFrame, tier: str = "Strong") -> pl.DataFrame:
    """Week-by-week record of one tier with running totals."""
    w = _rates(led.filter(pl.col("tier") == tier).group_by("season", "week").agg(_agg()).sort("season", "week"))
    return w.with_columns(
        pl.col("profit").cum_sum().alias("cum_profit"), pl.col("expected_profit").cum_sum().alias("cum_expected"),
        pl.col("staked").cum_sum().alias("cum_staked"), pl.col("wins").cum_sum().alias("cum_wins"),
        pl.col("losses").cum_sum().alias("cum_losses"), pl.col("pushes").cum_sum().alias("cum_pushes"),
    ).with_columns((pl.col("cum_profit") / pl.col("cum_staked")).alias("cum_roi"))
