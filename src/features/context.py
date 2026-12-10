"""Context features: a player's recent role and trend, his team's offense, the opponent's defense,
the game's betting lines and setting, and who is missing.

Two kinds of information, kept apart on purpose:

* From past games. Role, trend, team and defense features go through
  src.features.asof.build_point_in_time, so they only ever see games before the target week.
* About the target week itself, all public before kickoff: the schedule and betting lines, roof,
  rest days, the injury report (Questionable / Doubtful / Out), and weekly roster status (injured
  reserve, practice squad, cut, traded). Game-day inactives (roster status INA) are treated as
  active: they're announced 90 minutes before kickoff, after projections are logged.

Backtest caveat: nflverse lines are closing lines, which are slightly sharper than the lines
available when a projection is logged on Thursday.
"""
from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from src.features.asof import build_point_in_time, key_expr

HALF_LIFE = 4.0
TREND_GAMES = 5
EFF_GAMES = 16
DVP_HALF_LIFE = 6.0
UNAVAILABLE_REPORT = ("Out", "Doubtful")
ACTIVE_ROSTER = ("ACT", "INA")

SHARES = ("snap_share", "target_share", "carry_share", "rz_target_share", "rz_carry_share",
          "gl_carry_share", "air_yards_share")
TREND_STATS = ("targets", "carries", "attempts", "snap_share", "fp_half_ppr")
TEAM_OFF = ("off_plays", "off_dropbacks", "off_rushes", "neutral_pass_rate", "off_proe", "off_epa_play",
            "points_for", "team_targets", "rz_plays")
TEAM_DEF = ("def_epa_play", "def_pass_epa", "def_rush_epa", "def_plays_faced", "def_sacks_pbp", "points_against")
DVP_STATS = ("fp_half_ppr", "targets", "receptions", "receiving_yards", "carries", "rushing_yards",
             "attempts", "passing_yards", "tds")

# Feature columns the models use, grouped. The groups label "why" a projection moved in the dashboard.
FEATURE_GROUPS: dict[str, list[str]] = {
    "Role & usage": [f"role_{s}_{m}" for s in SHARES for m in ("ewm", "l5")]
                    + ["role_targets_l16", "role_carries_l16", "role_attempts_l16"],
    "Last-5 trend": [f"trend_{s}" for s in TREND_STATS] + ["role_weeks_since_played", "role_new_team"],
    "Efficiency": ["eff_yds_per_target", "eff_catch_rate", "eff_yds_per_carry", "eff_yds_per_att",
                   "eff_comp_rate", "eff_pass_td_rate", "eff_rec_td_rate", "eff_rush_td_rate"],
    "Team offense": [f"team_{c}" for c in TEAM_OFF],
    "Opponent defense": [f"opp_{c}" for c in TEAM_DEF]
                        + [f"dvp_{s}_idx" for s in DVP_STATS] + ["dvp_fp_rank"],
    "Vegas lines": ["game_implied_total", "game_spread", "game_total"],
    "Venue & rest": ["game_is_home", "game_rest_days", "game_rest_diff", "game_indoor", "game_div",
                     "game_primetime", "game_short_week", "week"],
    "Availability": ["avail_questionable", "avail_doubtful", "avail_vacated_target_share",
                     "avail_vacated_carry_share", "avail_vacated_air_share", "avail_returning_target_share",
                     "avail_returning_carry_share", "avail_qb_out"],
}
FEATURES: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]


@dataclass
class ContextData:
    """Everything besides player_game that context features read."""
    team_game: pl.DataFrame
    injuries: pl.DataFrame  # season, week, player_id, report_status
    rosters: pl.DataFrame   # season, week, player_id, team, status

    @classmethod
    def load(cls) -> "ContextData":
        from src.features.data import query
        tg = query("select * from team_game")
        inj = query("""
            -- older seasons fill game_type, newer ones season_type; keep the most severe status
            select cast(season as int) as season, cast(week as int) as week, gsis_id as player_id,
                   ['Out', 'Doubtful', 'Questionable'][min(case report_status when 'Out' then 1
                       when 'Doubtful' then 2 when 'Questionable' then 3 end)] as report_status
            from raw_injuries where gsis_id is not null and coalesce(season_type, game_type) = 'REG'
            group by all
        """)
        ros = query("""
            select season, week, gsis_id player_id, any_value(team) team, any_value(status) status
            from raw_rosters_weekly where gsis_id is not null and position in ('QB','RB','FB','WR','TE')
            group by all
        """)
        return cls(tg, inj, ros)


# ---------------------------------------------------------------- from past games (as_of guarded)
def role_state():
    """Per player: usage shares, last-5 slopes, efficiency, and how long since he last played."""
    def fn(hist: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
        h = hist.sort("season", "week").with_columns(
            *[pl.col(s).fill_null(0.0) for s in SHARES if s != "snap_share"],
            pl.int_range(pl.len()).reverse().over("player_id").alias("_ago"),  # 0 = most recent game
            (pl.col("passing_tds") + pl.col("rushing_tds") + pl.col("receiving_tds")).alias("_tds"),
        )
        aggs = [pl.col("team").last().alias("_last_team"), pl.col("season").last().alias("_ls"),
                pl.col("week").last().alias("_lw")]
        for s in SHARES:
            aggs += [pl.col(s).ewm_mean(half_life=HALF_LIFE, ignore_nulls=True).last().alias(f"role_{s}_ewm"),
                     pl.col(s).tail(TREND_GAMES).mean().alias(f"role_{s}_l5")]
        t = -pl.col("_ago").cast(pl.Float64)
        recent = pl.col("_ago") < TREND_GAMES
        for s in TREND_STATS:
            x = pl.col(s).cast(pl.Float64)
            tt, xx = t.filter(recent & x.is_not_null()), x.filter(recent & x.is_not_null())
            aggs.append((((tt - tt.mean()) * (xx - xx.mean())).sum() / ((tt - tt.mean()) ** 2).sum())
                        .alias(f"trend_{s}"))
        e = pl.col("_ago") < EFF_GAMES

        def tot(c):
            return pl.col(c).filter(e).sum()

        aggs += [
            tot("targets").alias("role_targets_l16"), tot("carries").alias("role_carries_l16"),
            tot("attempts").alias("role_attempts_l16"),
            (tot("receiving_yards") / tot("targets")).alias("eff_yds_per_target"),
            (tot("receptions") / tot("targets")).alias("eff_catch_rate"),
            (tot("rushing_yards") / tot("carries")).alias("eff_yds_per_carry"),
            (tot("passing_yards") / tot("attempts")).alias("eff_yds_per_att"),
            (tot("completions") / tot("attempts")).alias("eff_comp_rate"),
            (tot("passing_tds") / tot("attempts")).alias("eff_pass_td_rate"),
            (tot("receiving_tds") / tot("targets")).alias("eff_rec_td_rate"),
            (tot("rushing_tds") / tot("carries")).alias("eff_rush_td_rate"),
        ]
        out = h.group_by("player_id", maintain_order=True).agg(aggs)
        return out.with_columns(
            ((season - pl.col("_ls")) * 18 + week - pl.col("_lw")).alias("role_weeks_since_played"),
            pl.selectors.starts_with("trend_", "eff_").fill_nan(None),
        ).drop("_ls", "_lw")
    return fn


def team_state():
    """Per team: recent offensive volume and efficiency, and recent defense (for when it's the opponent)."""
    def fn(hist: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
        h = hist.sort("team", "season", "week", "game_id")
        return h.group_by("team", maintain_order=True).agg(
            *[pl.col(c).ewm_mean(half_life=HALF_LIFE, ignore_nulls=True).last().alias(f"team_{c}") for c in TEAM_OFF],
            *[pl.col(c).ewm_mean(half_life=HALF_LIFE, ignore_nulls=True).last().alias(f"opp_{c}") for c in TEAM_DEF],
        )
    return fn


def dvp_games(pg: pl.DataFrame) -> pl.DataFrame:
    """What each defense allowed to each position in each game (one row per game, defense, position)."""
    return (pg.with_columns((pl.col("passing_tds") + pl.col("rushing_tds") + pl.col("receiving_tds")).alias("tds"))
            .sort("season", "week", "opponent", "fantasy_pos", "player_id")  # fixed summation order
            .group_by("season", "week", "opponent", "fantasy_pos", maintain_order=True)
            .agg(*[pl.col(s).sum() for s in DVP_STATS])
            .with_columns((pl.col("opponent") + "|" + pl.col("fantasy_pos")).alias("def_key")))


def dvp_state():
    """Per defense and position: what it allowed recently, as an index (1.0 = league average) and a rank
    (1 = most fantasy points allowed)."""
    def fn(hist: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
        h = hist.sort("def_key", "season", "week")  # unique keys: a fully deterministic order
        d = h.group_by("def_key", "opponent", "fantasy_pos", maintain_order=True).agg(
            *[pl.col(s).ewm_mean(half_life=DVP_HALF_LIFE).last().alias(f"_v_{s}") for s in DVP_STATS])
        return d.with_columns(
            *[(pl.col(f"_v_{s}") / pl.col(f"_v_{s}").mean().over("fantasy_pos")).alias(f"dvp_{s}_idx") for s in DVP_STATS],
            pl.col("_v_fp_half_ppr").rank("ordinal", descending=True).over("fantasy_pos").alias("dvp_fp_rank"),
        ).select("def_key", pl.selectors.starts_with("dvp_"))
    return fn


# ---------------------------------------------------------------- about the target week (pre-game info)
def game_context(tg: pl.DataFrame, targets: list[tuple[int, int]]) -> pl.DataFrame:
    """Schedule, lines, rest and venue for each team's game in the target weeks."""
    t = pl.DataFrame(targets, schema=["season", "week"], orient="row").with_columns(pl.col("season", "week").cast(pl.Int32))
    g = tg.join(t, on=["season", "week"]).select(
        "season", "week", "team", "opponent", "is_home", "team_line_margin", "total_line", "implied_total",
        "rest_days", "div_game", "roof", "gametime", "gameday")
    opp = g.select("season", "week", pl.col("team").alias("opponent"), pl.col("rest_days").alias("_opp_rest"))
    wd = pl.col("gameday").str.to_date(strict=False).dt.weekday()
    return g.join(opp, on=["season", "week", "opponent"], how="left").select(
        "season", "week", "team", "opponent",
        pl.col("implied_total").alias("game_implied_total"),
        pl.col("team_line_margin").alias("game_spread"),
        pl.col("total_line").alias("game_total"),
        pl.col("is_home").cast(pl.Int8).alias("game_is_home"),
        pl.col("rest_days").alias("game_rest_days"),
        (pl.col("rest_days") - pl.col("_opp_rest")).alias("game_rest_diff"),
        pl.col("roof").is_in(["dome", "closed"]).cast(pl.Int8).alias("game_indoor"),
        pl.col("div_game").cast(pl.Int8).alias("game_div"),
        ((pl.col("gametime") >= "19:00") | wd.is_in([1, 4])).cast(pl.Int8).alias("game_primetime"),
        (pl.col("rest_days") <= 5).cast(pl.Int8).alias("game_short_week"),
    )


def availability(universe: pl.DataFrame, pg: pl.DataFrame, role: pl.DataFrame, ctx: ContextData) -> pl.DataFrame:
    """Own injury status, and the usage share of teammates who are newly out or newly back.

    Newly out: played in the team's previous game, and this week is Out/Doubtful, or off the active
    roster (IR, practice squad, cut, traded). Their share was in the team's recent games, so it's up
    for grabs. Players who were already out last game are left alone: their share is already
    redistributed in everyone's recent numbers.
    Newly back: played for the team earlier this season but not in its previous game, and active
    this week. Only counted when that week's roster has been published.
    """
    targets = universe.select("season", "week", "team").unique()
    k = key_expr()
    team_games = pg.select("season", "week", "team").unique().with_columns(k.alias("_k")).sort("_k")
    prev = (targets.with_columns(k.alias("_k")).sort("_k")
            .join_asof(team_games.select("team", pl.col("_k").alias("_pk"), pl.col("_k").alias("_k")),
                       on="_k", by="team", strategy="backward", allow_exact_matches=False))
    # Everyone who played for the team this season before the target week, and whether he played its last game
    season_players = (pg.with_columns(k.alias("_gk"))
                      .join(prev.select("season", "week", "team", "_k", "_pk"), left_on=["season", "team"],
                            right_on=["season", "team"], suffix="_t")
                      .filter(pl.col("_gk") < pl.col("_k"))
                      .group_by("season", pl.col("week_t").alias("week"), "team", "player_id")
                      .agg((pl.col("_gk") == pl.col("_pk").first()).any().alias("in_last"),
                           (pl.col("attempts").filter(pl.col("_gk") == pl.col("_pk").first()).sum()).alias("last_att")))
    # Same-season games only: in week 1 nobody is "newly" out or back.
    status = (ctx.injuries.select("season", "week", "player_id", "report_status")
              .join(ctx.rosters.select("season", "week", "player_id", pl.col("team").alias("_r_team"), "status"),
                    on=["season", "week", "player_id"], how="full", coalesce=True))
    rostered_weeks = ctx.rosters.select("season", "week").unique().with_columns(pl.lit(True).alias("_has_roster"))
    sp = (season_players
          .join(status, on=["season", "week", "player_id"], how="left")
          .join(rostered_weeks, on=["season", "week"], how="left")
          .join(role.select("season", "week", "player_id", "role_target_share_ewm", "role_carry_share_ewm",
                            "role_air_yards_share_ewm"), on=["season", "week", "player_id"], how="left")
          .with_columns(
              pl.col("_has_roster").fill_null(False),
              (pl.col("report_status").is_in(UNAVAILABLE_REPORT).fill_null(False)
               | (pl.col("_has_roster") & (pl.col("_r_team").is_null() | (pl.col("_r_team") != pl.col("team"))
                                           | ~pl.col("status").is_in(ACTIVE_ROSTER).fill_null(False)))
               ).alias("unavail")))
    out_now = pl.col("in_last") & pl.col("unavail")
    back_now = ~pl.col("in_last") & ~pl.col("unavail") & pl.col("_has_roster")
    sp = sp.sort("season", "week", "team", "player_id")  # fixed summation order: deterministic floats
    team_level = sp.group_by("season", "week", "team", maintain_order=True).agg(
        pl.col("role_target_share_ewm").filter(out_now).sum().alias("_vt"),
        pl.col("role_carry_share_ewm").filter(out_now).sum().alias("_vc"),
        pl.col("role_air_yards_share_ewm").filter(out_now).sum().alias("_va"),
        pl.col("role_target_share_ewm").filter(back_now).sum().alias("_rt"),
        pl.col("role_carry_share_ewm").filter(back_now).sum().alias("_rc"),
        # starting QB = most pass attempts in the previous game
        pl.col("unavail").sort_by("last_att", "player_id", descending=[True, False]).first().alias("_qb_unavail"),
    )
    own = sp.select("season", "week", "team", "player_id", "in_last", "unavail",
                    "role_target_share_ewm", "role_carry_share_ewm", "role_air_yards_share_ewm")
    u = (universe.select("season", "week", "player_id", "team")
         .join(team_level, on=["season", "week", "team"], how="left")
         .join(own, on=["season", "week", "team", "player_id"], how="left")
         .join(status.select("season", "week", "player_id", "report_status"), on=["season", "week", "player_id"], how="left"))
    self_out = (pl.col("in_last") & pl.col("unavail")).fill_null(False)
    self_back = (~pl.col("in_last") & ~pl.col("unavail")).fill_null(False)

    def minus_self(team_col, own_col, cond):
        return (pl.col(team_col).fill_null(0) - pl.when(cond).then(pl.col(own_col).fill_null(0)).otherwise(0)).clip(0)

    return u.select(
        "season", "week", "player_id",
        (pl.col("report_status") == "Questionable").fill_null(False).cast(pl.Int8).alias("avail_questionable"),
        (pl.col("report_status") == "Doubtful").fill_null(False).cast(pl.Int8).alias("avail_doubtful"),
        minus_self("_vt", "role_target_share_ewm", self_out).alias("avail_vacated_target_share"),
        minus_self("_vc", "role_carry_share_ewm", self_out).alias("avail_vacated_carry_share"),
        minus_self("_va", "role_air_yards_share_ewm", self_out).alias("avail_vacated_air_share"),
        minus_self("_rt", "role_target_share_ewm", self_back).alias("avail_returning_target_share"),
        minus_self("_rc", "role_carry_share_ewm", self_back).alias("avail_returning_carry_share"),
        pl.col("_qb_unavail").fill_null(False).cast(pl.Int8).alias("avail_qb_out"),
    )


# ---------------------------------------------------------------- everything together
def context_features(pg: pl.DataFrame, universe: pl.DataFrame, ctx: ContextData) -> pl.DataFrame:
    """One row per universe row (season, week, player_id), with every column in FEATURES that applies.

    universe needs season, week, player_id, team, fantasy_pos: the player's team and position that week.
    """
    targets = [tuple(r) for r in universe.select("season", "week").unique().sort("season", "week").iter_rows()]
    role = build_point_in_time(pg, targets, role_state())
    tg_played = ctx.team_game.filter(pl.col("points_for").is_not_null())
    team = build_point_in_time(tg_played, targets, team_state(), entity="team")
    dvp = build_point_in_time(dvp_games(pg), targets, dvp_state(), entity="def_key")
    game = game_context(ctx.team_game, targets)
    avail = availability(universe, pg, role, ctx)

    u = universe.select("season", "week", "player_id", "team", "fantasy_pos")
    off = team.select("season", "week", "team", pl.selectors.starts_with("team_"))
    opp = team.select("season", "week", pl.col("team").alias("opponent"), pl.selectors.starts_with("opp_"))
    out = (u.join(role, on=["season", "week", "player_id"], how="left")
           .with_columns((pl.col("_last_team").is_not_null() & (pl.col("_last_team") != pl.col("team")))
                         .cast(pl.Int8).alias("role_new_team")).drop("_last_team")
           .join(game, on=["season", "week", "team"], how="left")
           .join(off, on=["season", "week", "team"], how="left")
           .join(opp, on=["season", "week", "opponent"], how="left")
           .with_columns((pl.col("opponent") + "|" + pl.col("fantasy_pos")).alias("def_key"))
           .join(dvp, on=["season", "week", "def_key"], how="left")
           .join(avail, on=["season", "week", "player_id"], how="left"))
    cols = [c for c in FEATURES if c in out.columns and c != "week"]
    floats = [c for c in cols if out.schema[c].is_float()]
    return out.select("season", "week", "player_id", *cols).with_columns(
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in floats)
