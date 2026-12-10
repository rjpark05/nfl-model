"""Log projections for an upcoming week, before kickoff.

    python -m scripts.predict_week [--season 2026 --week 14] [--refresh | --force] [--no-update]

By default it first refreshes the current season's data (update_season), so injuries and rosters are current.
Writes predictions/<season>_wk<WW>.parquet and predictions/context/. Commit them before the games start.
Run it again with --refresh after Friday's final injury report: games that haven't kicked off are
re-projected (players ruled Out drop out), games that already started keep their original rows.
"""
import argparse

import nflreadpy as nfl
import polars as pl

from scripts._common import setup_logging
from src.config import PRIMARY_MODEL, current_season
from src.features.context import ContextData
from src.features.data import player_games
from src.models.gbm import ContextGBM
from src.models.stat_averages import all_average_models
from src.predict.weekly import build_week, week_universe, write_context, write_log
from src.scoring import DEFAULT_FORMAT


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int)
    p.add_argument("--week", type=int)
    p.add_argument("--force", action="store_true", help="overwrite an existing log")
    p.add_argument("--refresh", action="store_true",
                   help="update an existing log for games that haven't kicked off (keeps rows for started games)")
    p.add_argument("--no-update", action="store_true", help="skip refreshing data first")
    p.add_argument("--top", type=int, default=15, help="rows to print per position")
    a = p.parse_args()
    season = a.season or current_season()
    week = a.week or int(nfl.get_current_week())

    if not a.no_update:
        from src.ingest import sources
        from src.ingest.build_db import build
        sources.ingest_season(current_season(), force=True)
        sources.ingest_ff_rankings_week()
        build()

    pg = player_games()
    df = build_week(season, week, [*all_average_models(), ContextGBM()], pg=pg, ctx=ContextData.load())
    path = write_log(df, season, week, force=a.force, refresh=a.refresh)
    _, ruled_out = week_universe(season, week, pg)
    write_context(season, week, df, ruled_out, pg)

    fp = f"fp_{DEFAULT_FORMAT}"
    show = df.filter(pl.col("model") == PRIMARY_MODEL)
    pl.Config.set_tbl_rows(a.top)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    pl.Config.set_tbl_cols(16)
    cols = {
        "QB": ["attempts", "passing_yards", "passing_tds", "passing_interceptions", "carries", "rushing_yards"],
        "RB": ["carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards"],
        "WR": ["targets", "receptions", "receiving_yards", "receiving_tds"],
        "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
    }
    for pos, c in cols.items():
        t = show.filter(pl.col("fantasy_pos") == pos).sort(fp, descending=True).head(a.top)
        print(f"\n{pos} — {season} week {week} ({PRIMARY_MODEL}, {DEFAULT_FORMAT})")
        print(t.select("player_name", "team", "opponent", "injury_status", *[pl.col(x).round(1) for x in c],
                       pl.col(fp).round(1)))
    print(f"\nlogged {show.height} players × {df['model'].n_unique()} models to {path}; "
          f"{ruled_out.height} players ruled Out were left out")


if __name__ == "__main__":
    main()
