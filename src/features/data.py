"""Load core tables from DuckDB as Polars frames."""
from __future__ import annotations

import duckdb
import polars as pl

from src.config import DB_PATH


def query(sql: str, db_path=DB_PATH) -> pl.DataFrame:
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.sql(sql).pl()


def player_games(db_path=DB_PATH) -> pl.DataFrame:
    """All skill-position player-games, sorted chronologically."""
    return query("select * from player_game order by season, week, player_id", db_path)


def regular_season_weeks(pg: pl.DataFrame, start_season: int, end_season: int | None = None) -> list[tuple[int, int]]:
    """(season, week) pairs of regular-season weeks that have been played."""
    df = pg.filter((pl.col("game_type") == "REG") & (pl.col("season") >= start_season))
    if end_season is not None:
        df = df.filter(pl.col("season") <= end_season)
    return [tuple(r) for r in df.select("season", "week").unique().sort("season", "week").iter_rows()]
