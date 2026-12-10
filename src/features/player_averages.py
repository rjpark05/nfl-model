"""Per-player stat averages, the inputs to the average-based stat projections.

Always run through src.features.asof.build_point_in_time (see player_features()); the function made
by `averages_state` only ever sees games before the target week.

For every stat in src.scoring.STATS it outputs one column per method, named `<method>__<stat>`:

  last3, last5  mean of the player's last 3 / 5 games (spans seasons)
  ewm           exponentially weighted mean over all past games (half-life of EWM_HALF_LIFE games),
                so recent games count most but older games are never dropped
  season        this season's mean; before the first game of the season, falls back to last
                season's mean, then to last5
  shrunk        this season's mean pulled toward last season's mean by SHRINK_K pseudo-games:
                (n * season + k * prior) / (n + k). Early in a season it leans on last year; by
                midseason it's mostly this year. Rookies (no prior season) use their season mean.

It also outputs context: games_this_season, games_total, last_pos, last_team, last_key, and recent
snap share / target share (last 3 games).
"""
from __future__ import annotations

import polars as pl

from src.features.asof import build_point_in_time
from src.scoring import STATS

METHODS = ("last3", "last5", "ewm", "season", "shrunk")
EWM_HALF_LIFE = 4.0
SHRINK_K = 4.0


def averages_state(stats: tuple[str, ...] = STATS):
    def fn(hist: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
        h = hist.sort("season", "week")
        this = pl.col("season") == season
        prev = pl.col("season") == season - 1
        aggs: list[pl.Expr] = [
            this.sum().alias("games_this_season"),
            pl.len().alias("games_total"),
            pl.col("fantasy_pos").last().alias("last_pos"),
            pl.col("team").last().alias("last_team"),
            (pl.col("season") * 100 + pl.col("week")).last().alias("last_key"),
            pl.col("snap_share").tail(3).mean().alias("snap_share_l3"),
            pl.col("target_share").tail(3).mean().alias("target_share_l3"),
        ]
        for s in stats:
            c = pl.col(s)
            aggs += [
                c.tail(3).mean().alias(f"last3__{s}"),
                c.tail(5).mean().alias(f"last5__{s}"),
                c.ewm_mean(half_life=EWM_HALF_LIFE, adjust=True).last().alias(f"ewm__{s}"),
                c.filter(this).mean().alias(f"_cur__{s}"),
                c.filter(prev).mean().alias(f"_prev__{s}"),
            ]
        out = h.group_by("player_id", maintain_order=True).agg(aggs)
        n = pl.col("games_this_season")
        derived = []
        for s in stats:
            cur, prv = pl.col(f"_cur__{s}"), pl.col(f"_prev__{s}")
            derived += [
                pl.coalesce(cur, prv, pl.col(f"last5__{s}")).alias(f"season__{s}"),
                pl.when(prv.is_null()).then(cur)
                .when(cur.is_null()).then(prv)
                .otherwise((n * cur + SHRINK_K * prv) / (n + SHRINK_K))
                .fill_null(pl.col(f"last5__{s}"))
                .alias(f"shrunk__{s}"),
            ]
        return out.with_columns(derived).drop(pl.selectors.starts_with("_cur__", "_prev__"))

    return fn


def player_features(player_games: pl.DataFrame, targets: list[tuple[int, int]]) -> pl.DataFrame:
    """Point-in-time average features for each (season, week) in targets: one row per player
    with any history."""
    return build_point_in_time(player_games, targets, averages_state())
