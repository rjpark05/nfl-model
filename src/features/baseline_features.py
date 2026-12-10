"""Features for the baseline models. Point-in-time via src.features.asof (never call these directly
on unfiltered data; use build_point_in_time)."""
from __future__ import annotations

import polars as pl


def baseline_state(target: str = "fp_ppr", windows: tuple[int, ...] = (3, 5)):
    """Make a feature_fn computing each player's recent and season averages of `target`.

    Output per player_id:
      last{N}_<target>         mean over the player's last N games (any season, including playoffs)
      season_avg_<target>      mean over this season's games so far (null before the player's first game)
      prev_season_avg_<target> mean over last season's games
      games_this_season, games_total, last_pos, last_team, last_key
    """

    def fn(hist: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
        h = hist.sort("season", "week")
        by = h.group_by("player_id", maintain_order=True)
        aggs = [pl.col(target).tail(n).mean().alias(f"last{n}_{target}") for n in windows]
        aggs += [
            pl.col(target).filter(pl.col("season") == season).mean().alias(f"season_avg_{target}"),
            pl.col(target).filter(pl.col("season") == season - 1).mean().alias(f"prev_season_avg_{target}"),
            (pl.col("season") == season).sum().alias("games_this_season"),
            pl.len().alias("games_total"),
            pl.col("fantasy_pos").last().alias("last_pos"),
            pl.col("team").last().alias("last_team"),
            (pl.col("season") * 100 + pl.col("week")).last().alias("last_key"),
        ]
        return by.agg(aggs)

    return fn
