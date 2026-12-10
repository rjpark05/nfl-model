"""The live loop: log a week's projections before kickoff, then score them once the games are played.

Log file: predictions/<season>_wk<WW>.parquet, one row per (model, player). It includes the projected
stat line, fantasy points in every format, and context: opponent, lines, injury status, matchup, role
and trend, teammate availability, FantasyPros expert rank (when archived), the context model's
"why" breakdown (why_<group>) and its floor/ceiling (fp_half_ppr_lo / _hi). Players ruled Out are
not projected; they're listed in predictions/context/<season>_wk<WW>_out.parquet, next to each
projected player's last 5 games (_recent.parquet).
Audit columns:
  logged_at           UTC time the row was written
  kickoff_utc         that game's scheduled kickoff
  pre_kickoff         logged_at < kickoff_utc. Only these rows count as honest predictions
  code_version        git commit of the code that made the prediction ("-dirty" = uncommitted changes)

A log is never overwritten unless force=True, so a pre-kickoff log can't be silently replaced
with a later one. refresh=True updates only the games that haven't kicked off yet. Committing predictions/ to git adds a second, independent timestamp.
"""
from __future__ import annotations

import datetime as dt
import logging
import subprocess
from pathlib import Path

import polars as pl

from src.config import FIRST_SEASON, PREDICTIONS, ROOT
from src.eval.metrics import position_week_metrics, stat_errors
from src.eval.uncertainty import interval
from src.features.context import ContextData, context_features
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


# Context columns kept in the log for display and audit (all of them are model inputs)
LOG_CONTEXT = ["dvp_fp_rank", "dvp_fp_half_ppr_idx", "dvp_targets_idx", "dvp_carries_idx", "dvp_passing_yards_idx",
               "opp_def_epa_play", "game_spread", "game_rest_days", "game_rest_diff", "game_indoor", "game_div",
               "game_primetime", "team_off_plays", "team_neutral_pass_rate",
               "role_snap_share_l5", "role_target_share_l5", "role_carry_share_l5", "role_rz_target_share_l5",
               "role_rz_carry_share_l5", "role_air_yards_share_l5", "trend_targets", "trend_carries",
               "trend_attempts", "trend_snap_share", "trend_fp_half_ppr", "role_weeks_since_played",
               "avail_vacated_target_share", "avail_vacated_carry_share", "avail_returning_target_share",
               "avail_qb_out"]
RECENT_GAMES = 5
RECENT_COLS = ["season", "week", "player_id", "team", "opponent", "snap_share", "target_share", "carry_share",
               "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions", "carries",
               "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds",
               *[f"fp_{f}" for f in FORMATS]]


def context_dir() -> Path:
    return PREDICTIONS / "context"


def week_universe(season: int, week: int, pg: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Players to project: active skill players on that week's roster, on teams that play that week,
    minus anyone ruled Out on the injury report. Returns (universe, ruled_out).
    If that week's roster isn't published yet, uses everyone who played for a team in the last
    4 weeks, on their most recent team."""
    roster = query(f"""
        select gsis_id player_id, team, position roster_pos from raw_rosters_weekly
        where season = {season} and week = {week} and status in ('ACT', 'INA') and position in {SKILL}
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
    # a player can have several report rows: keep the most severe status
    injuries = query(f"""
        select gsis_id player_id,
               ['Out', 'Doubtful', 'Questionable'][min(case report_status when 'Out' then 1
                   when 'Doubtful' then 2 when 'Questionable' then 3 end)] injury_status,
               any_value(report_primary_injury) injury
        from raw_injuries where season = {season} and week = {week} and gsis_id is not null group by 1
    """)
    uni = (roster.unique("player_id")
           .join(games, on="team", how="inner")
           .join(injuries, on="player_id", how="left"))
    out = uni.filter(pl.col("injury_status") == "Out")
    if out.height:
        log.info("%s players ruled Out are not projected", out.height)
    return uni.filter((pl.col("injury_status") != "Out") | pl.col("injury_status").is_null()), out


def ecr_for_week(season: int, week: int, kickoff_min: dt.datetime) -> pl.DataFrame | None:
    """FantasyPros expert consensus positional rank (half-PPR pages if archived, else PPR), from the
    latest archived scrape in the 7 days before the week's first kickoff (src.ingest.sources.ingest_ff_rankings_week). None if there's none."""
    from src.config import RAW
    first = kickoff_min.date()
    files = [f for f in (RAW / "ff_rankings_week").glob("date=*.parquet")
             if first - dt.timedelta(days=7) <= dt.date.fromisoformat(f.stem[5:]) <= first]
    if not files:
        return None
    # pages are named by position, sometimes with a scoring prefix ("qb", "ppr-rb", "half-ppr-wr", ...)
    e = pl.read_parquet(max(files)).with_columns(
        pl.col("page").str.extract(r"(qb|rb|wr|te)$").alias("_pos"),
        pl.col("page").str.contains("half").alias("_half")).filter(pl.col("_pos").is_not_null())
    e = e.sort("_half", descending=True).unique(["fantasypros_id", "_pos"], keep="first")
    ids = query("select distinct fantasypros_id, gsis_id player_id from raw_ff_playerids "
                "where fantasypros_id is not null and gsis_id is not null")
    return (e.select(pl.col("fantasypros_id").cast(pl.Int64), pl.col("ecr").alias("ecr_overall"),
                     pl.col("pos_rank").str.extract(r"(\d+)$").cast(pl.Int32).alias("ecr_pos_rank"))
            .join(ids.with_columns(pl.col("fantasypros_id").cast(pl.Int64)), on="fantasypros_id")
            .unique("player_id", keep="first").drop("fantasypros_id"))


def build_week(season: int, week: int, models: list[StatModel], pg: pl.DataFrame | None = None,
               ctx: ContextData | None = None) -> pl.DataFrame:
    pg = player_games() if pg is None else pg
    ctx = ContextData.load() if ctx is None else ctx
    uni, _ = week_universe(season, week, pg)
    feats = player_features(pg, [(season, week)])
    df = uni.join(feats, on="player_id", how="inner")
    no_history = uni.height - df.height
    if no_history:
        log.info("%s rostered players have no NFL games yet and are not projected", no_history)
    names = pg.group_by("player_id").agg(pl.col("player_name").last())
    df = df.join(names, on="player_id", how="left").with_columns(
        pl.coalesce(pl.col("last_pos"), pl.col("roster_pos").replace("FB", "RB")).alias("fantasy_pos"),
        pl.lit(season, pl.Int32).alias("season"), pl.lit(week, pl.Int32).alias("week"),
    )
    df = df.join(context_features(pg, df.select("season", "week", "player_id", "team", "fantasy_pos"), ctx),
                 on=["season", "week", "player_id"], how="left")
    ecr = ecr_for_week(season, week, df["kickoff_utc"].min()) if df.height else None
    if ecr is not None:
        df = df.join(ecr, on="player_id", how="left")
    context = ["season", "week", "player_id", "player_name", "fantasy_pos", "team", "opponent", "game_id",
               "is_home", "team_line_margin", "total_line", "implied_total", "injury_status", "injury",
               "games_this_season", "snap_share_l3", "target_share_l3", "kickoff_utc",
               *[c for c in ("ecr_pos_rank", "ecr_overall") if c in df.columns],
               *[c for c in LOG_CONTEXT if c in df.columns]]
    now = dt.datetime.now(dt.timezone.utc)
    out = []
    train = None
    if any(m.needs_training for m in models):
        from src.eval.backtest import make_dataset
        from src.features.data import regular_season_weeks
        past = [t for t in regular_season_weeks(pg, FIRST_SEASON) if t < (season, week) and t != (FIRST_SEASON, 1)]
        train = make_dataset(pg, past, ctx=ctx)
    resid = _residuals()
    for m in models:
        m.fit(train)
        stats = m.predict_stats(df)
        rows = pl.concat([df.select(context), stats.select(STATS)], how="horizontal").with_columns(
            pl.lit(m.name).alias("model"),
            *[fantasy_points(f, projected=True).alias(f"fp_{f}") for f in FORMATS],
        )
        if hasattr(m, "explain"):
            rows = pl.concat([rows, m.explain(df)], how="horizontal")
        if resid is not None and m.name == "gbm_context":
            rows = interval(resid, rows, f"fp_{DEFAULT_FORMAT}")
        out.append(rows)
    return pl.concat(out, how="diagonal_relaxed").with_columns(
        pl.lit(now).alias("logged_at"),
        (pl.lit(now) < pl.col("kickoff_utc")).alias("pre_kickoff"),
        pl.lit(code_version()).alias("code_version"),
    ).sort("model", f"fp_{DEFAULT_FORMAT}", descending=[False, True])


def _residuals() -> pl.DataFrame | None:
    p = ROOT / "reports" / "data" / f"residuals_{DEFAULT_FORMAT}.parquet"
    return pl.read_parquet(p) if p.exists() else None


def write_context(season: int, week: int, logged: pl.DataFrame, ruled_out: pl.DataFrame, pg: pl.DataFrame) -> None:
    """Small companion files for the dashboard: each projected player's last 5 games, and who was
    left out because he was ruled Out."""
    ids = logged.select("player_id").unique()
    from src.features.asof import as_of
    recent = (as_of(pg, season, week).join(ids, on="player_id").sort("season", "week")
              .group_by("player_id", maintain_order=True).tail(RECENT_GAMES).select(RECENT_COLS))
    d = context_dir()
    d.mkdir(parents=True, exist_ok=True)
    recent.write_parquet(d / f"{season}_wk{week:02d}_recent.parquet")
    names = pg.group_by("player_id").agg(pl.col("player_name").last(), pl.col("fantasy_pos").last(),
                                          pl.col("fp_half_ppr").tail(5).mean().alias("fp_half_ppr_last5"))
    ruled_out.select("player_id", "team", "opponent", "injury_status", "injury").join(
        names, on="player_id", how="inner").write_parquet(d / f"{season}_wk{week:02d}_out.parquet")


def write_log(df: pl.DataFrame, season: int, week: int, force: bool = False, refresh: bool = False) -> Path:
    """Write the week's log. An existing log is only replaced with force=True, or updated with
    refresh=True: rows for games that haven't kicked off yet are replaced (e.g. after Friday's
    injury report), and rows for games that already started are kept exactly as first logged."""
    path = log_path(season, week)
    if path.exists() and refresh:
        old = pl.read_parquet(path)
        started = df.filter(~pl.col("pre_kickoff"))["game_id"].unique().to_list()
        keep = old.filter(pl.col("game_id").is_in(started))
        df = pl.concat([keep, df.filter(~pl.col("game_id").is_in(started))], how="diagonal_relaxed")
        log.info("refresh: kept %s rows for %s games already started, replaced the rest",
                 keep.height, len(started))
    elif path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass refresh=True to update games that haven't started, "
                              "or force=True to overwrite (this replaces the pre-game log)")
    late = df.filter(~pl.col("pre_kickoff"))["game_id"].n_unique()
    if late:
        log.warning("%s games have rows with pre_kickoff=false", late)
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
