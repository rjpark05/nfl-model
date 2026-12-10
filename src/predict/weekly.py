"""The live loop: log a week's projections before kickoff, then score them once the games are played.

Log file: predictions/<season>_wk<WW>.parquet, one row per (model, player). It includes the projected
stat line, fantasy points in every format, and context: opponent, lines, injury status, snap share.
Audit columns:
  logged_at           UTC time the row was written
  kickoff_utc         that game's scheduled kickoff
  pre_kickoff         logged_at < kickoff_utc. Only these rows count as honest predictions
  code_version        git commit of the code that made the prediction ("-dirty" = uncommitted changes)

A log is never overwritten unless force=True, so a pre-kickoff log can't be silently replaced
with a later one. Committing predictions/ to git adds a second, independent timestamp.
"""
from __future__ import annotations

import datetime as dt
import logging
import subprocess
from pathlib import Path

import polars as pl

from src.config import FIRST_SEASON, PREDICTIONS, ROOT
from src.eval.metrics import position_week_metrics, stat_errors
from src.features.data import player_games, query
from src.features.player_averages import player_features
from src.models.base import StatModel
from src.scoring import DEFAULT_FORMAT, FORMATS, STATS, fantasy_points

log = logging.getLogger(__name__)

SKILL = ("QB", "RB", "FB", "WR", "TE")


def log_path(season: int, week: int) -> Path:
    return PREDICTIONS / f"{season}_wk{week:02d}.parquet"


def scored_path(season: int, week: int) -> Path:
    return PREDICTIONS / "scored" / f"{season}_wk{week:02d}.parquet"


def code_version() -> str:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    sha = git("rev-parse", "--short", "HEAD") or "unknown"
    return sha + ("-dirty" if git("status", "--porcelain", "--", "src", "scripts") else "")


def week_universe(season: int, week: int, pg: pl.DataFrame) -> pl.DataFrame:
    """Players to project: active skill players on that week's roster, on teams that play that week.
    If that week's roster isn't published yet, uses everyone who played for a team in the last
    4 weeks, on their most recent team."""
    roster = query(f"""
        select gsis_id player_id, team, position roster_pos from raw_rosters_weekly
        where season = {season} and week = {week} and status = 'ACT' and position in {SKILL}
          and gsis_id is not null
    """)
    if roster.height == 0:
        log.warning("no weekly roster for %s wk%s; using recent participants", season, week)
        recent = pg.filter((pl.col("season") == season) & (pl.col("week").is_between(week - 4, week - 1)))
        roster = recent.sort("week").group_by("player_id").agg(
            pl.col("team").last(), pl.col("position").last().alias("roster_pos"))
    games = query(f"""
        select team, opponent, game_id, is_home, team_line_margin, total_line, implied_total,
               strptime(gameday || ' ' || gametime, '%Y-%m-%d %H:%M') kickoff_et
        from team_game where season = {season} and week = {week}
    """).with_columns(
        pl.col("kickoff_et").dt.replace_time_zone("America/New_York").dt.convert_time_zone("UTC").alias("kickoff_utc")
    ).drop("kickoff_et")
    injuries = query(f"""
        select gsis_id player_id, any_value(report_status) injury_status,
               any_value(report_primary_injury) injury
        from raw_injuries where season = {season} and week = {week} group by 1
    """)
    return (
        roster.unique("player_id")
        .join(games, on="team", how="inner")
        .join(injuries, on="player_id", how="left")
    )


def build_week(season: int, week: int, models: list[StatModel], pg: pl.DataFrame | None = None) -> pl.DataFrame:
    pg = player_games() if pg is None else pg
    uni = week_universe(season, week, pg)
    feats = player_features(pg, [(season, week)])
    df = uni.join(feats, on="player_id", how="inner")
    no_history = uni.height - df.height
    if no_history:
        log.info("%s rostered players have no NFL games yet and are not projected", no_history)
    names = pg.group_by("player_id").agg(pl.col("player_name").last())
    df = df.join(names, on="player_id", how="left").with_columns(
        pl.coalesce(pl.col("last_pos"), pl.col("roster_pos").replace("FB", "RB")).alias("fantasy_pos")
    )
    context = ["season", "week", "player_id", "player_name", "fantasy_pos", "team", "opponent", "game_id",
               "is_home", "team_line_margin", "total_line", "implied_total", "injury_status", "injury",
               "games_this_season", "snap_share_l3", "target_share_l3", "kickoff_utc"]
    now = dt.datetime.now(dt.timezone.utc)
    out = []
    train = None
    if any(m.needs_training for m in models):
        from src.eval.backtest import make_dataset
        from src.features.data import regular_season_weeks
        past = [t for t in regular_season_weeks(pg, FIRST_SEASON + 1) if t < (season, week)]
        train = make_dataset(pg, past)
    for m in models:
        m.fit(train)
        stats = m.predict_stats(df)
        out.append(pl.concat([df.select(context), stats.select(STATS)], how="horizontal").with_columns(
            pl.lit(m.name).alias("model"),
            *[fantasy_points(f, projected=True).alias(f"fp_{f}") for f in FORMATS],
        ))
    return pl.concat(out).with_columns(
        pl.lit(now).alias("logged_at"),
        (pl.lit(now) < pl.col("kickoff_utc")).alias("pre_kickoff"),
        pl.lit(code_version()).alias("code_version"),
    ).sort("model", f"fp_{DEFAULT_FORMAT}", descending=[False, True])


def write_log(df: pl.DataFrame, season: int, week: int, force: bool = False) -> Path:
    path = log_path(season, week)
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass force=True to overwrite (this replaces the pre-game log)")
    late = df.filter(~pl.col("pre_kickoff"))["game_id"].n_unique()
    if late:
        log.warning("%s games had already kicked off; their rows have pre_kickoff=false", late)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    return path


def score_week(season: int, week: int, fmt: str = DEFAULT_FORMAT) -> dict[str, pl.DataFrame]:
    """Join a logged week to what happened. Only pre_kickoff rows are scored. Players who were
    projected but didn't play are counted separately (did_not_play): that's the availability error
    the backtest can't see."""
    preds = pl.read_parquet(log_path(season, week)).filter(pl.col("pre_kickoff"))
    actual = player_games().filter((pl.col("season") == season) & (pl.col("week") == week)).select(
        "player_id", *[pl.col(s).alias(f"actual__{s}") for s in STATS], pl.col(f"fp_{fmt}").alias("actual"))
    if actual.height == 0:
        raise ValueError(f"no results in the database for {season} wk{week}; run update_season first")
    played_games = set(query(f"select game_id from team_game where season={season} and week={week} "
                             f"and points_for is not null")["game_id"])
    preds = preds.filter(pl.col("game_id").is_in(played_games))
    j = preds.join(actual, on="player_id", how="left").with_columns(
        pl.col("actual").is_null().alias("did_not_play"),
        pl.col(f"fp_{fmt}").alias("pred"),
        *[pl.col(s).alias(f"pred__{s}") for s in STATS],
    )
    j.write_parquet(_mkdir(scored_path(season, week)))
    played = j.filter(~pl.col("did_not_play"))
    pw = position_week_metrics(played)
    dnp = j.group_by("model").agg(
        pl.col("did_not_play").sum().alias("projected_but_dnp"),
        pl.col("pred").filter(pl.col("did_not_play")).sum().round(1).alias("points_projected_for_dnp"),
    )
    return {"position_week": pw, "stats": stat_errors(played), "dnp": dnp, "rows": j}


def _mkdir(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
