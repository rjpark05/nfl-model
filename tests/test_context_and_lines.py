"""Context features can't see the future; the log refresh keeps started games; sportsbook math."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from src.config import DB_PATH
from src.features.asof import key_expr, week_key
from src.predict.lines import book_lines, norm_name, score_lines
from tests.test_leakage import corrupt_future

needs_db = pytest.mark.skipif(not DB_PATH.exists(), reason="database not built")


@needs_db
@pytest.mark.parametrize("season,week", [(2022, 6), (2024, 12)])
def test_context_features_unchanged_by_future(season, week):
    """Corrupt every player-game and every team result at or after the target week: context features
    for the target week must not move. (The target week's schedule, lines and injury report are
    pre-game information and are deliberately left intact.)"""
    from src.features.context import ContextData, context_features
    from src.features.data import player_games

    pg = player_games()
    ctx = ContextData.load()
    uni = pg.filter((pl.col("season") == season) & (pl.col("week") == week)).select(
        "season", "week", "player_id", "team", "fantasy_pos")
    a = context_features(pg, uni, ctx).sort("player_id")

    k = week_key(season, week)
    tg = ctx.team_game
    results = [c for c in tg.columns if c.startswith(("off_", "def_", "points_", "team_targets", "rz_"))]
    rng = np.random.default_rng(3)
    tg_bad = pl.concat([tg.filter(key_expr() < k),
                        tg.filter(key_expr() >= k).with_columns(
                            pl.Series(c, rng.normal(50, 10, tg.filter(key_expr() >= k).height)) for c in results
                            if tg.schema[c].is_numeric())], how="diagonal_relaxed")
    ctx_bad = type(ctx)(tg_bad, ctx.injuries, ctx.rosters)
    b = context_features(corrupt_future(pg, season, week), uni, ctx_bad).sort("player_id")
    assert a.height == uni.height
    assert a.equals(b)


def test_refresh_keeps_rows_for_started_games(tmp_path, monkeypatch):
    import src.predict.weekly as w
    monkeypatch.setattr(w, "log_path", lambda s, wk: tmp_path / f"{s}_wk{wk:02d}.parquet")
    t0 = dt.datetime(2026, 12, 10, 18, tzinfo=dt.timezone.utc)
    first = pl.DataFrame({"game_id": ["tnf", "sun"], "player_id": ["a", "b"], "fp": [10.0, 12.0],
                          "pre_kickoff": [True, True], "logged_at": [t0, t0]})
    w.write_log(first, 2026, 14)
    later = pl.DataFrame({"game_id": ["tnf", "sun"], "player_id": ["a", "b"], "fp": [99.0, 15.0],
                          "pre_kickoff": [False, True], "logged_at": [t0, t0] })
    w.write_log(later, 2026, 14, refresh=True)
    got = pl.read_parquet(tmp_path / "2026_wk14.parquet").sort("game_id")
    assert got.filter(pl.col("game_id") == "tnf")["fp"].item() == 10.0  # original pre-kickoff row kept
    assert got.filter(pl.col("game_id") == "sun")["fp"].item() == 15.0  # not started: updated
    assert got["pre_kickoff"].all()


def test_norm_name():
    assert norm_name("Kenneth Walker III") == norm_name("Kenneth Walker") == "kenneth walker"
    assert norm_name("Ja'Marr Chase") == "jamarr chase"
    assert norm_name("Amon-Ra St. Brown") == "amonra st brown"


def _props(over: int, under: int, point: float = 64.5) -> pl.DataFrame:
    base = dict(event_id="e", home_team="DET", away_team="TEN", commence_time=dt.datetime(2026, 12, 13),
                bookmaker="draftkings", book="DraftKings", stat="receiving_yards", player_name="Amon-Ra St. Brown",
                point=point)
    return pl.DataFrame([{**base, "side": "Over", "price": over}, {**base, "side": "Under", "price": under}])


def test_no_vig_probability():
    even = book_lines(_props(-110, -110))
    assert even["book_p_over"].item() == pytest.approx(0.5)
    fav = book_lines(_props(-150, 120))
    # implied 0.6 and 0.4545 -> normalized 0.569
    assert fav["book_p_over"].item() == pytest.approx(0.6 / (0.6 + 100 / 220), rel=1e-6)


def test_score_lines_lean():
    cmp = pl.DataFrame({"player_id": ["a", "a", "b"], "stat": ["receiving_yards", "receptions", "receiving_yards"],
                        "line": [64.5, 5.5, 40.0], "model_proj": [70.0, 5.0, 45.0], "diff": [5.5, -0.5, 5.0],
                        "edge": [0.1, -0.02, 0.06]})
    actual = pl.DataFrame({"player_id": ["a", "b"], "receiving_yards": [80.0, 40.0], "receptions": [7.0, 3.0]})
    g = score_lines(cmp, actual).sort("player_id", "stat")
    # a yards: leaned over, went over; a receptions: leaned under, went over; b: push
    assert g["lean_correct"].to_list() == [True, False, None]


def test_prob_over_decreases_with_line():
    from src.eval.uncertainty import PCTS, prob_over
    rows = [("WR", "receiving_yards", 0, -np.inf, np.inf, int(p), float(v))
            for p, v in zip(PCTS, np.linspace(-40, 60, PCTS.size))]
    t = pl.DataFrame(rows, schema=["fantasy_pos", "stat", "bin", "lo", "hi", "pct", "resid"], orient="row")
    ps = [prob_over(t, "WR", "receiving_yards", 60.0, line) for line in (30.0, 60.0, 90.0)]
    assert ps[0] > ps[1] > ps[2]
