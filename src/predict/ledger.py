"""A permanent record of the Sportsbook tab's picks, graded as the games finish.

make score records the week's picks (every tier) from the full slate, exactly as the dashboard shows
them. A pick is locked once its game kicks off: later runs, line pulls or model refreshes don't change
it, so the record shows what the dashboard said at kickoff. Picks for games not yet played are
refreshed on each run. Re-record a week from scratch with make score RERECORD=1.

Every pick is a single $100 bet at the best price found (the "optimal line"):
  to_win  what it pays if it hits (100 x payout)
  ev      what the model expected it to make: model chance x to_win - chance of losing x 100
  profit  what it made: to_win, -100, or 0 on a push
  status  won / lost / push, pending (game not played yet) or void (player didn't play: stake back)

Weekly EV is the sum of ev over the week's bets that stand (not void); lifetime EV is the running sum.
Each pick also carries closing line value (src/eval/market.py): its first and last line before kickoff.
Over many weeks, actual profit against lifetime EV is the honest test of the model's edges.

Stored locally in data/processed/pick_ledger.parquet (not committed: it holds sportsbook prices).
"""
from __future__ import annotations

import datetime as dt

import polars as pl

from src.config import PROCESSED

LEDGER = PROCESSED / "pick_ledger.parquet"
STAKE = 100.0
SETTLED = ["won", "lost", "push"]
PICK_COLS = ["player_id", "player_name", "fantasy_pos", "team", "opponent", "stat", "side", "line", "book",
             "price", "model_proj", "model_p", "book_p", "market_p", "p", "k", "edge", "price_edge", "ev", "tier",
             "commence_time"]
GRADE_COLS = ["actual", "won", "profit", "status"]
CLV_COLS = ["pulls", "open_line", "close_line", "open_p", "close_p", "clv_line", "clv_p", "beat_close"]
KEEP = ["season", "week", *PICK_COLS, "to_win", *GRADE_COLS, *CLV_COLS, "recorded_at", "code_version"]


def load(path=None) -> pl.DataFrame | None:
    path = path or LEDGER
    if not path.exists():
        return None
    led = pl.read_parquet(path)
    if "status" not in led.columns:  # written before statuses existed: every row was a graded bet
        led = led.with_columns(pl.when(pl.col("won").is_null()).then(pl.lit("push"))
                               .when(pl.col("won")).then(pl.lit("won")).otherwise(pl.lit("lost")).alias("status"))
    if "to_win" not in led.columns:
        from src.predict.lines import payout
        led = led.with_columns((STAKE * payout(pl.col("price"))).alias("to_win"))
    return led


def grade(pk: pl.DataFrame, actual: pl.DataFrame, final_teams: set[str]) -> pl.DataFrame:
    """Settle picks against actual stats. actual: player_id + one column per stat, for players who
    played. final_teams: teams whose game is in the database. A pick with no stat line is void if its
    team's game is final (the player didn't play) and pending otherwise."""
    from src.predict.lines import payout
    a = actual.unpivot(index="player_id", variable_name="stat", value_name="actual")
    j = pk.drop([c for c in GRADE_COLS if c in pk.columns]).join(a, on=["player_id", "stat"], how="left")
    status = (pl.when(pl.col("actual").is_null())
              .then(pl.when(pl.col("team").is_in(list(final_teams))).then(pl.lit("void")).otherwise(pl.lit("pending")))
              .when(pl.col("actual") == pl.col("line")).then(pl.lit("push"))
              .when((pl.col("side") == "Over") == (pl.col("actual") > pl.col("line"))).then(pl.lit("won"))
              .otherwise(pl.lit("lost")))
    return j.with_columns(status.alias("status"), (STAKE * payout(pl.col("price"))).alias("to_win")).with_columns(
        pl.when(pl.col("status") == "won").then(True).when(pl.col("status") == "lost").then(False)
        .otherwise(None).alias("won"),
        pl.when(pl.col("status") == "won").then(pl.col("to_win")).when(pl.col("status") == "lost").then(-STAKE)
        .when(pl.col("status") == "push").then(0.0).otherwise(None).alias("profit"))


def record_week(pk: pl.DataFrame, actual: pl.DataFrame, final_teams: set[str], season: int, week: int,
                code_version: str, force: bool = False, now: dt.datetime | None = None,
                path=None, history: pl.DataFrame | None = None) -> pl.DataFrame:
    """Merge the week's current picks (picks() output, whole slate) into the ledger and grade them.
    Picks already recorded for games that have kicked off are kept as they were unless force.
    history: src.eval.market.line_history of the week's pulls, for closing line value (refreshed
    every run, since it only reads the archived pulls)."""
    path = path or LEDGER
    now = now or dt.datetime.now(dt.timezone.utc)
    led = load(path)
    this = (pl.col("season") == season) & (pl.col("week") == week)
    new = pk.select([c for c in PICK_COLS if c in pk.columns]).with_columns(
        pl.lit(dt.datetime.now(dt.timezone.utc)).alias("recorded_at"), pl.lit(code_version).alias("code_version"))
    if led is not None and not force:
        locked = led.filter(this & (pl.col("commence_time") <= now)).drop("season", "week")
        new = pl.concat([locked, new.join(locked, on=["player_id", "stat"], how="anti")], how="diagonal_relaxed")
    week_rows = grade(new, actual, final_teams)
    if history is not None:
        from src.eval.market import with_clv
        week_rows = with_clv(week_rows, history)
    week_rows = week_rows.with_columns(
        pl.lit(season).cast(pl.Int32).alias("season"), pl.lit(week).cast(pl.Int32).alias("week"))
    week_rows = week_rows.select([c for c in KEEP if c in week_rows.columns])
    led = week_rows if led is None else pl.concat([led.filter(~this), week_rows], how="diagonal_relaxed")
    led = led.sort("season", "week", "tier", "player_name", "stat")
    path.parent.mkdir(parents=True, exist_ok=True)
    led.write_parquet(path)
    return led


def _agg() -> list[pl.Expr]:
    st = pl.col("status")
    bets = st != "void"
    return [
        bets.sum().alias("picks"),
        (st == "won").sum().alias("wins"),
        (st == "lost").sum().alias("losses"),
        (st == "push").sum().alias("pushes"),
        (st == "pending").sum().alias("pending"),
        (st == "void").sum().alias("void"),
        (st.is_in(SETTLED).sum() * STAKE).alias("staked"),
        pl.col("profit").fill_null(0).sum().alias("profit"),
        pl.col("ev").filter(bets).sum().alias("ev"),
        pl.col("ev").filter(st.is_in(SETTLED)).sum().alias("ev_settled"),
    ]


def _rates(df: pl.DataFrame) -> pl.DataFrame:
    decided = pl.col("wins") + pl.col("losses")
    return df.with_columns(
        pl.when(decided > 0).then(pl.col("wins") / decided).alias("win_rate"),
        pl.when(pl.col("staked") > 0).then(pl.col("profit") / pl.col("staked")).alias("roi"),
    )


def tally(led: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    """Record, profit and EV per group (default: per tier)."""
    by = by or ["tier"]
    return _rates(led.group_by(by).agg(_agg()))


def running(led: pl.DataFrame, tier: str = "Strong") -> pl.DataFrame:
    """Week-by-week totals for one tier: weekly EV and profit, and lifetime (running) EV and profit."""
    w = _rates(led.filter(pl.col("tier") == tier).group_by("season", "week").agg(_agg()).sort("season", "week"))
    return w.with_columns(
        pl.col("profit").cum_sum().alias("cum_profit"), pl.col("ev").cum_sum().alias("cum_ev"),
        pl.col("ev_settled").cum_sum().alias("cum_ev_settled"),
        pl.col("staked").cum_sum().alias("cum_staked"), pl.col("wins").cum_sum().alias("cum_wins"),
        pl.col("losses").cum_sum().alias("cum_losses"), pl.col("pushes").cum_sum().alias("cum_pushes"),
        pl.col("pending").cum_sum().alias("cum_pending"),
    ).with_columns(pl.when(pl.col("cum_staked") > 0).then(pl.col("cum_profit") / pl.col("cum_staked")).alias("cum_roi"))


def strong_picks(led: pl.DataFrame) -> pl.DataFrame:
    """Every Strong pick, newest week first, biggest EV first within a week."""
    return led.filter(pl.col("tier") == "Strong").sort(["season", "week", "ev"], descending=True)
