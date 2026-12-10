"""One idempotent function per nflverse source.

Each per-season source is written to data/raw/<source>/season=YYYY.parquet; running it again
overwrites that file. Writes are atomic (a temp file, then a rename), so an interrupted run never
leaves a half-written file. Seasons that are finished are skipped if their file already exists,
unless force=True.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
from pathlib import Path
from typing import Callable

import nflreadpy as nfl
import polars as pl

from src.config import RAW, current_season

log = logging.getLogger(__name__)


def _write(df: pl.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)
    return path


def season_path(source: str, season: int) -> Path:
    return RAW / source / f"season={season}.parquet"


# source name -> (loader(season) -> DataFrame, first season available)
SEASONAL: dict[str, tuple[Callable[[int], pl.DataFrame], int]] = {
    "pbp": (lambda s: nfl.load_pbp(s), 1999),
    "player_stats": (lambda s: nfl.load_player_stats(s, summary_level="week"), 1999),
    "team_stats": (lambda s: nfl.load_team_stats(s, summary_level="week"), 1999),
    "schedules": (lambda s: nfl.load_schedules(s), 1999),
    "snap_counts": (lambda s: nfl.load_snap_counts(s), 2012),
    "ngs_passing": (lambda s: nfl.load_nextgen_stats(s, stat_type="passing"), 2016),
    "ngs_rushing": (lambda s: nfl.load_nextgen_stats(s, stat_type="rushing"), 2016),
    "ngs_receiving": (lambda s: nfl.load_nextgen_stats(s, stat_type="receiving"), 2016),
    "ftn_charting": (lambda s: nfl.load_ftn_charting(s), 2022),
    "rosters_weekly": (lambda s: nfl.load_rosters_weekly(s), 2002),
    "depth_charts": (lambda s: nfl.load_depth_charts(s), 2001),
    "injuries": (lambda s: nfl.load_injuries(s), 2009),
    # Lags about a season behind; ingest_season skips it with a warning when it isn't published yet.
    "participation": (lambda s: nfl.load_participation(s), 2016),
}


def ingest_source(source: str, season: int, force: bool = False) -> Path | None:
    loader, first = SEASONAL[source]
    if season < first:
        return None
    path = season_path(source, season)
    finished = season < current_season()
    if finished and path.exists() and not force:
        log.info("skip %s %s (exists)", source, season)
        return path
    df = loader(season)
    if df.height == 0:
        log.warning("%s %s returned 0 rows; not written", source, season)
        return None
    log.info("wrote %s %s: %s rows", source, season, df.height)
    return _write(df, path)


def ingest_season(season: int, force: bool = False, sources: list[str] | None = None) -> dict[str, str]:
    """Pull every per-season source. Returns {source: 'ok' | 'skipped' | 'error: ...'}."""
    status: dict[str, str] = {}
    for src in sources or SEASONAL:
        try:
            status[src] = "ok" if ingest_source(src, season, force) else "skipped"
        except Exception as e:  # one broken source shouldn't block the rest
            log.warning("%s %s failed: %s", src, season, e)
            status[src] = f"error: {type(e).__name__}: {str(e)[:120]}"
    return status


def ingest_reference() -> None:
    """Sources that are not per-season: overwritten with the latest copy."""
    _write(nfl.load_ff_playerids(), RAW / "ff_playerids" / "latest.parquet")
    _write(nfl.load_players(), RAW / "players" / "latest.parquet")
    _write(nfl.load_teams(), RAW / "teams" / "latest.parquet")
    _write(nfl.load_ff_rankings("draft"), RAW / "ff_rankings_draft" / "latest.parquet")


def ingest_ff_rankings_week() -> Path:
    """FantasyPros weekly ECR is a current-only snapshot, so archive one file per scrape date.

    History only exists from the first day this runs; the data can't be backfilled.
    """
    df = nfl.load_ff_rankings("week")
    scrape = str(df["scrape_date"].max()) if "scrape_date" in df.columns else dt.date.today().isoformat()
    return _write(df, RAW / "ff_rankings_week" / f"date={scrape[:10]}.parquet")
