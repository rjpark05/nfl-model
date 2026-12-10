"""Build data/db/nfl.duckdb from data/raw. Fully rebuilt on every run; there's no state to drift.

Tables
  raw_<source>   views over the raw Parquet (all seasons)
  player_id_map  pfr_id -> gsis_id (built from weekly rosters, then the ff id map)
  team_game      one row per team per game: volume, tendencies, EPA for/against, lines, DST points
  player_game    one row per skill player per game: box score, snaps, red zone, lines, fantasy points

Fantasy points are computed here from components (not taken from nflverse's columns) so every
scoring format is defined in one place.
"""
from __future__ import annotations

import logging

import duckdb

from src.config import DB_DIR, DB_PATH, RAW

log = logging.getLogger(__name__)

SEASONAL_VIEWS = [
    "pbp", "player_stats", "team_stats", "schedules", "snap_counts", "ngs_passing", "ngs_rushing",
    "ngs_receiving", "ftn_charting", "rosters_weekly", "depth_charts", "injuries", "participation",
]
REFERENCE_VIEWS = ["ff_playerids", "players", "teams", "ff_rankings_draft"]

# --- scoring ---------------------------------------------------------------------------------
_OFF_FP_CORE = """
    0.04 * passing_yards + 4 * passing_tds - 2 * passing_interceptions
  + 0.1 * rushing_yards + 6 * rushing_tds
  + 0.1 * receiving_yards + 6 * receiving_tds
  + 2 * (passing_2pt_conversions + rushing_2pt_conversions + receiving_2pt_conversions)
  - 2 * (sack_fumbles_lost + rushing_fumbles_lost + receiving_fumbles_lost)
  + 6 * special_teams_tds
"""


def _glob(source: str) -> str:
    return str(RAW / source / "*.parquet")


def build(db_path=DB_PATH) -> None:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".duckdb.tmp")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    try:
        _views(con)
        _id_map(con)
        _team_game(con)
        _player_game(con)
        for t in ("team_game", "player_game"):
            n = con.execute(f"select count(*) from {t}").fetchone()[0]
            log.info("built %s: %s rows", t, n)
    finally:
        con.close()
    tmp.replace(db_path)
    log.info("database written to %s", db_path)


TEAM_COLUMNS = ("team", "posteam", "defteam", "home_team", "away_team", "opponent", "opponent_team",
                "recent_team", "td_team", "club_code")


def _views(con: duckdb.DuckDBPyConnection) -> None:
    # Relocated franchises are normalized to their current codes, so a franchise has one key across years.
    con.execute("""create or replace macro norm_team(t) as
        case t when 'OAK' then 'LV' when 'SD' then 'LAC' when 'STL' then 'LA' else t end""")
    # Views hold absolute paths, so the .duckdb file only resolves on this machine. That's fine
    # because it's rebuildable and gitignored.
    for src in SEASONAL_VIEWS:
        if not list((RAW / src).glob("*.parquet")):
            log.warning("no raw files for %s; view not created", src)
            continue
        scan = f"read_parquet('{_glob(src)}', union_by_name=true, hive_partitioning=false)"
        cols = [r[0] for r in con.execute(f"describe select * from {scan}").fetchall()]
        fix = [c for c in TEAM_COLUMNS if c in cols]
        replace = f" replace ({', '.join(f'norm_team({c}) as {c}' for c in fix)})" if fix else ""
        con.execute(f"create or replace view raw_{src} as select *{replace} from {scan}")
    for src in REFERENCE_VIEWS:
        if (RAW / src / "latest.parquet").exists():
            con.execute(f"create or replace view raw_{src} as select * from read_parquet('{RAW / src / 'latest.parquet'}')")


def _id_map(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
    create or replace table player_id_map as
    with r as (
        select pfr_id, gsis_id, count(*) n from raw_rosters_weekly
        where pfr_id is not null and gsis_id is not null group by all
    ), r1 as (
        select pfr_id, arg_max(gsis_id, n) gsis_id from r group by pfr_id
    ), f as (
        select pfr_id, any_value(gsis_id) gsis_id from raw_ff_playerids
        where pfr_id is not null and gsis_id is not null group by pfr_id
    )
    select pfr_id, gsis_id, 'rosters' src from r1
    union all
    select f.pfr_id, f.gsis_id, 'ff_playerids' from f anti join r1 using (pfr_id)
    """)


def _team_game(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"""
    create or replace table team_game as
    with sched as (
        -- one row per team per game, from the team's perspective. team_line_margin = expected margin (positive = favored),
        -- which is the opposite sign of a betting spread. nflverse spread_line > 0 means the home team is favored.
        select game_id, season, week, game_type, gameday, home_team team, away_team opponent, 1 is_home,
               home_score points_for, away_score points_against, spread_line team_line_margin, total_line,
               (total_line + spread_line) / 2 implied_total, home_rest rest_days, roof, surface, temp, wind, div_game
        from raw_schedules
        union all
        select game_id, season, week, game_type, gameday, away_team, home_team, 0,
               away_score, home_score, -spread_line, total_line,
               (total_line - spread_line) / 2, away_rest, roof, surface, temp, wind, div_game
        from raw_schedules
    ), plays as (
        select * from raw_pbp
        where (pass = 1 or rush = 1) and posteam is not null and coalesce(aborted_play, 0) = 0
              and coalesce(qb_kneel, 0) = 0 and coalesce(qb_spike, 0) = 0
              and coalesce(two_point_attempt, 0) = 0
    ), off as (
        select game_id, posteam team,
            count(*) off_plays,
            sum(pass) off_dropbacks,
            sum(rush) off_rushes,
            avg(epa) off_epa_play,
            avg(success) off_sr,
            avg(epa) filter (where pass = 1) off_pass_epa,
            avg(success) filter (where pass = 1) off_pass_sr,
            avg(epa) filter (where rush = 1) off_rush_epa,
            avg(success) filter (where rush = 1) off_rush_sr,
            avg(pass_oe) / 100 off_proe,
            count(*) filter (where wp between 0.2 and 0.8 and down in (1, 2) and half_seconds_remaining > 120) neutral_plays,
            avg(pass) filter (where wp between 0.2 and 0.8 and down in (1, 2) and half_seconds_remaining > 120) neutral_pass_rate,
            sum(sack) off_sacks_taken,
            count(*) filter (where yardline_100 <= 20) rz_plays,
            count(*) filter (where yardline_100 <= 20 and pass = 1 and receiver_player_id is not null) rz_targets,
            count(*) filter (where yardline_100 <= 20 and rush = 1 and rusher_player_id is not null) rz_carries,
            count(*) filter (where yardline_100 <= 5 and rush = 1 and rusher_player_id is not null) gl_carries,
            sum(air_yards) filter (where receiver_player_id is not null) team_air_yards
        from plays group by all
    ), ts as (
        select game_id, team, season_type,
            attempts, completions, passing_yards, passing_tds, passing_interceptions, carries, rushing_yards, rushing_tds,
            targets team_targets,
            def_sacks, def_interceptions, fumble_recovery_opp def_fumble_rec, def_safeties, def_tds,
            special_teams_tds, def_qb_hits, def_pass_defended
        from raw_team_stats
    )
    select s.*, ts.* exclude (game_id, team),
        o.* exclude (game_id, team),
        -- what this defense allowed = the opponent's offense in the same game
        d.off_plays def_plays_faced, d.off_epa_play def_epa_play, d.off_sr def_sr,
        d.off_pass_epa def_pass_epa, d.off_pass_sr def_pass_sr, d.off_rush_epa def_rush_epa, d.off_rush_sr def_rush_sr,
        d.off_sacks_taken def_sacks_pbp, d.off_dropbacks def_dropbacks_faced,
        -- DST fantasy points (standard: sack 1, INT 2, fumble rec 2, safety 2, TD 6, points-allowed tiers)
        coalesce(ts.def_sacks, 0) + 2 * coalesce(ts.def_interceptions, 0) + 2 * coalesce(ts.def_fumble_rec, 0)
        + 2 * coalesce(ts.def_safeties, 0) + 6 * (coalesce(ts.def_tds, 0) + coalesce(ts.special_teams_tds, 0))
        + case when s.points_against is null then null
               when s.points_against = 0 then 10 when s.points_against <= 6 then 7
               when s.points_against <= 13 then 4 when s.points_against <= 20 then 1
               when s.points_against <= 27 then 0 when s.points_against <= 34 then -1 else -4 end
          as dst_fp
    from sched s
    left join ts using (game_id, team)
    left join off o on o.game_id = s.game_id and o.team = s.team
    left join off d on d.game_id = s.game_id and d.team = s.opponent
    """)


def _player_game(con: duckdb.DuckDBPyConnection) -> None:
    # Base = player_stats UNION players with offensive snaps but no stat line. Without the snap-only rows,
    # zero-point games would be invisible and every average would be biased upward.
    con.execute(f"""
    create or replace table player_game as
    with ps as (
        select * from raw_player_stats
        where position in ('QB', 'RB', 'FB', 'WR', 'TE')
           or coalesce(attempts, 0) + coalesce(carries, 0) + coalesce(targets, 0) > 0
    ), snaps as (
        select sc.game_id, m.gsis_id player_id, sc.team, sc.position, sc.player,
               sc.offense_snaps, sc.offense_pct
        from raw_snap_counts sc join player_id_map m on m.pfr_id = sc.pfr_player_id
        where sc.position in ('QB', 'RB', 'FB', 'WR', 'TE')
        qualify row_number() over (partition by sc.game_id, m.gsis_id order by sc.offense_snaps desc) = 1
    ), team_snaps as (
        -- a team's offensive snaps = max player snaps / offense_pct (the most robust approach)
        select game_id, team, round(max(offense_snaps / nullif(offense_pct, 0))) team_off_snaps
        from raw_snap_counts where offense_pct > 0 group by all
    ), base as (
        select coalesce(ps.game_id, sn.game_id) game_id, coalesce(ps.player_id, sn.player_id) player_id,
               coalesce(ps.team, sn.team) team,
               coalesce(ps.player_display_name, sn.player) player_name,
               coalesce(sn.position, ps.position) position,
               sn.offense_snaps, sn.offense_pct snap_share,
               ps.* exclude (game_id, player_id, team, position, player_name, player_display_name, headshot_url,
                             season, week, season_type, opponent_team, fantasy_points, fantasy_points_ppr)
        from ps full outer join snaps sn on sn.game_id = ps.game_id and sn.player_id = ps.player_id
        where coalesce(ps.player_id, sn.player_id) is not null
          and coalesce(sn.position, ps.position) in ('QB', 'RB', 'FB', 'WR', 'TE')
    ), pbp_p as (
        select game_id, receiver_player_id player_id,
               count(*) filter (where yardline_100 <= 20) rz_targets, 0 rz_carries, 0 gl_carries,
               count(*) filter (where yardline_100 <= 10) inside10_targets
        from raw_pbp where pass = 1 and receiver_player_id is not null and coalesce(two_point_attempt, 0) = 0 group by all
        union all
        select game_id, rusher_player_id,
               0, count(*) filter (where yardline_100 <= 20), count(*) filter (where yardline_100 <= 5), 0
        from raw_pbp where rush = 1 and rusher_player_id is not null and coalesce(two_point_attempt, 0) = 0 group by all
    ), rz as (
        select game_id, player_id, sum(rz_targets) rz_targets, sum(rz_carries) rz_carries,
               sum(gl_carries) gl_carries, sum(inside10_targets) inside10_targets
        from pbp_p group by all
    ), filled as (
        select b.* replace (
            {', '.join(f'coalesce({c}, 0) as {c}' for c in _ZERO_FILL)}
        ),
        case when b.position = 'FB' then 'RB' else b.position end fantasy_pos,
        coalesce(rz.rz_targets, 0) rz_targets, coalesce(rz.rz_carries, 0) rz_carries,
        coalesce(rz.gl_carries, 0) gl_carries, coalesce(rz.inside10_targets, 0) inside10_targets
        from base b left join rz using (game_id, player_id)
    ), scored as (
        select *, ({_OFF_FP_CORE})::double fp_std,
               ({_OFF_FP_CORE} + 0.5 * receptions)::double fp_half_ppr,
               ({_OFF_FP_CORE} + 1.0 * receptions)::double fp_ppr
        from filled
    )
    select tg.season, tg.week, tg.game_type, tg.gameday, f.game_id, f.player_id, f.player_name, f.position,
           f.fantasy_pos, f.team, tg.opponent, tg.is_home, tg.team_line_margin, tg.total_line, tg.implied_total,
           f.* exclude (game_id, player_id, player_name, position, fantasy_pos, team),
           ts.team_off_snaps,
           tg.team_targets, tg.carries team_carries, tg.team_air_yards, tg.off_dropbacks team_dropbacks,
           tg.rz_targets team_rz_targets, tg.rz_carries team_rz_carries, tg.gl_carries team_gl_carries,
           f.rz_targets / nullif(tg.rz_targets, 0) rz_target_share,
           f.rz_carries / nullif(tg.rz_carries, 0) rz_carry_share,
           f.gl_carries / nullif(tg.gl_carries, 0) gl_carry_share,
           f.carries / nullif(tg.carries, 0) carry_share
    from scored f
    join team_game tg on tg.game_id = f.game_id and tg.team = f.team
    left join team_snaps ts on ts.game_id = f.game_id and ts.team = f.team
    """)
    # Note: nflverse's snap counts and player_stats can disagree on team abbreviations for relocated teams.
    # The join to team_game drops any mismatches, so log how many there are.
    lost = con.execute("""
        select count(*) from raw_player_stats ps
        where position in ('QB','RB','FB','WR','TE')
          and not exists (select 1 from player_game pg where pg.game_id = ps.game_id and pg.player_id = ps.player_id)
    """).fetchone()[0]
    if lost:
        log.warning("%s player_stats rows did not land in player_game (team/game mismatch)", lost)


_ZERO_FILL = [
    "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
    "sack_fumbles_lost", "passing_air_yards", "passing_2pt_conversions", "carries", "rushing_yards",
    "rushing_tds", "rushing_fumbles_lost", "rushing_2pt_conversions", "receptions", "targets",
    "receiving_yards", "receiving_tds", "receiving_fumbles_lost", "receiving_air_yards",
    "receiving_yards_after_catch", "receiving_2pt_conversions", "special_teams_tds",
    "target_share", "air_yards_share", "wopr", "passing_epa", "rushing_epa", "receiving_epa",
]
