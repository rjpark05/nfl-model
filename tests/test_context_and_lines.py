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


# --- Odds API key cache ---------------------------------------------------------------------------
import datetime as _dt
import io
import json as _json
import stat
import urllib.error

import pytest

from src.ingest import odds


def test_key_cache_roundtrip_expiry_and_permissions(tmp_path):
    path = tmp_path / "k" / "key.json"
    assert odds.cached_key(path) is None
    odds.cache_key("abc123", 2, path)
    assert odds.cached_key(path) == "abc123"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    past = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(minutes=1)).isoformat()
    path.write_text(_json.dumps({"key": "abc123", "expires_at": past}))
    assert odds.cached_key(path) is None and not path.exists()   # expired -> deleted
    path.write_text("not json")
    assert odds.cached_key(path) is None and not path.exists()   # corrupt -> deleted


def test_parse_hours():
    assert odds.parse_hours("") == odds.DEFAULT_CACHE_HOURS
    assert odds.parse_hours(" 6 ") == 6
    for bad in ("0", "-1", "25", "abc"):
        with pytest.raises(ValueError):
            odds.parse_hours(bad)


def test_key_order_env_then_cache_then_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, "KEY_CACHE", tmp_path / "key.json")
    monkeypatch.setenv("ODDS_API_KEY", "envkey")
    odds.cache_key("cachedkey", 1)
    assert odds.api_key() == ("envkey", "env")
    monkeypatch.delenv("ODDS_API_KEY")
    assert odds.api_key() == ("cachedkey", "cache")
    odds.forget_key()
    monkeypatch.setattr(odds, "prompt_key", lambda: "typed")
    assert odds.api_key() == ("typed", "prompt")


def test_no_terminal_means_missing_key(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, "KEY_CACHE", tmp_path / "key.json")
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    monkeypatch.setattr(odds.sys, "stdin", io.StringIO(""))
    with pytest.raises(odds.MissingKey):
        odds.api_key()


def _http_error(code, body):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(_json.dumps(body).encode()))


def test_errors_classified(monkeypatch):
    def raiser(err):
        def f(*a, **k):
            raise err
        return f
    monkeypatch.setattr(odds.urllib.request, "urlopen",
                        raiser(_http_error(401, {"message": "API key is invalid", "error_code": "INVALID_KEY"})))
    with pytest.raises(odds.KeyRejected):
        odds._get("k", "/events")
    monkeypatch.setattr(odds.urllib.request, "urlopen",
                        raiser(_http_error(401, {"message": "Usage quota has been reached",
                                                 "error_code": "OUT_OF_USAGE_CREDITS"})))
    with pytest.raises(odds.OutOfCredits):
        odds._get("k", "/events")


def test_rejected_cached_key_is_dropped_and_reprompted_once(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, "KEY_CACHE", tmp_path / "key.json")
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    odds.cache_key("stale", 1)
    monkeypatch.setattr(odds, "prompt_key", lambda: "fresh")

    def fake_get(key, path, **params):
        if key == "stale":
            raise odds.KeyRejected("bad")
        return [], {"x-requests-remaining": "500"}
    monkeypatch.setattr(odds, "_get", fake_get)
    key, events, _ = odds._events()
    assert key == "fresh" and events == [] and not (tmp_path / "key.json").exists()

    monkeypatch.setattr(odds, "prompt_key", lambda: "stale")    # a typed key that's rejected stops
    with pytest.raises(odds.MissingKey):
        odds._events()


# --- sportsbook picks -----------------------------------------------------------------------------
from src.predict.lines import picks


def _cmp_rows(rows):
    base = dict(fantasy_pos="WR", team="NYJ", opponent="DEN", injury_status=None, diff=0.0, edge=0.0,
                commence_time=None)
    return pl.DataFrame([{**base, **r} for r in rows])


def test_picks_side_best_book_ev_and_lean_adjustment():
    rows = [  # player A: model likes the over; FanDuel has the better price for it
        dict(player_id="A", player_name="A", stat="receiving_yards", book="DraftKings", line=50.5, over_price=-120,
             under_price=100, book_p_over=0.53, model_proj=70.0, model_p_over=0.70),
        dict(player_id="A", player_name="A", stat="receiving_yards", book="FanDuel", line=50.5, over_price=-105,
             under_price=-115, book_p_over=0.50, model_proj=70.0, model_p_over=0.70),
        # three more players set the slate's median lean for the stat at -0.05
        *[dict(player_id=x, player_name=x, stat="receiving_yards", book="FanDuel", line=40.5, over_price=-110,
               under_price=-110, book_p_over=0.50, model_proj=40.0, model_p_over=0.45) for x in "BCD"],
    ]
    p = picks(_cmp_rows(rows))
    a = p.filter(pl.col("player_id") == "A").row(0, named=True)
    assert a["side"] == "Over" and a["book"] == "FanDuel" and a["n_books"] == 2
    assert abs(a["lean_adj"] - (-0.05)) < 1e-9          # median of 0.17, 0.20, -0.05, -0.05, -0.05
    assert abs(a["model_p"] - 0.75) < 1e-9 and abs(a["edge"] - 0.25) < 1e-9
    assert abs(a["ev"] - 100 * (0.75 * 100 / 105 - 0.25)) < 1e-6
    assert "DraftKings 50.5 (-120)" in a["other_books"]
    assert a["tier"] == "Strong"                          # 25 pts, under 80%, no role gap (70 / 50.5 < 2)
    b = p.filter(pl.col("player_id") == "B").row(0, named=True)
    assert b["tier"] == "Pass" and abs(b["edge"]) < 1e-9  # after the adjustment B agrees with the book


def test_role_gap_flags_every_prop_of_that_player():
    rows = [
        dict(player_id="Q", player_name="Q", stat="attempts", book="DraftKings", line=30.5, over_price=-110,
             under_price=-110, book_p_over=0.5, model_proj=15.0, model_p_over=0.2),
        dict(player_id="Q", player_name="Q", stat="passing_tds", book="DraftKings", line=0.5, over_price=-200,
             under_price=160, book_p_over=0.64, model_proj=0.45, model_p_over=0.40),
        dict(player_id="R", player_name="R", stat="attempts", book="DraftKings", line=30.5, over_price=-110,
             under_price=-110, book_p_over=0.5, model_proj=33.0, model_p_over=0.6),
    ]
    p = picks(_cmp_rows(rows))
    tiers = dict(zip(p["player_id"] + ":" + p["stat"], p["tier"]))
    assert tiers["Q:attempts"] == "Check news" and tiers["Q:passing_tds"] == "Check news"
    assert tiers["R:attempts"] != "Check news"


def test_score_picks_won_push_and_profit():
    from src.predict.lines import score_picks
    pk = pl.DataFrame({"player_id": ["A", "B", "C"], "stat": ["receptions"] * 3, "side": ["Over", "Under", "Over"],
                       "line": [4.5, 4.5, 4.0], "price": [120, -110, -110]})
    actual = pl.DataFrame({"player_id": ["A", "B", "C"], "receptions": [6.0, 6.0, 4.0]})
    g = score_picks(pk, actual).sort("player_id")
    assert g["won"].to_list() == [True, False, None]
    assert g["profit"].to_list() == [120.0, -100.0, 0.0]


# --- pick ledger ----------------------------------------------------------------------------------
def _graded(tier_won_profit_ev):
    return pl.DataFrame([dict(player_id=f"P{i}", player_name=f"P{i}", fantasy_pos="WR", team="NYJ", opponent="DEN",
                              stat="receptions", side="Over", line=4.5, book="FanDuel", price=-110, model_proj=5.0,
                              model_p=0.6, book_p=0.5, edge=0.1, ev=ev, tier=t, commence_time=None, actual=5.0,
                              won=w, profit=pr) for i, (t, w, pr, ev) in enumerate(tier_won_profit_ev)])


def test_ledger_freezes_weeks_and_tallies(tmp_path):
    from src.predict import ledger
    path = tmp_path / "ledger.parquet"
    wk1 = _graded([("Strong", True, 90.91, 20.0), ("Strong", False, -100.0, 25.0), ("Pass", None, 0.0, 1.0)])
    led, rec = ledger.record_week(wk1, 2026, 14, "abc", path=path)
    assert rec and led.height == 3
    # recording the same week again (e.g. new thresholds) leaves it as it was
    led, rec = ledger.record_week(_graded([("Strong", False, -100.0, 5.0)]), 2026, 14, "def", path=path)
    assert not rec and led.height == 3 and set(led["code_version"]) == {"abc"}
    led, _ = ledger.record_week(_graded([("Strong", True, 120.0, 30.0)]), 2026, 15, "abc", path=path)
    run = ledger.running(led, "Strong")
    assert run["picks"].to_list() == [2, 1]
    last = run.row(-1, named=True)
    assert (last["cum_wins"], last["cum_losses"], last["cum_pushes"]) == (2, 1, 0)
    assert abs(last["cum_profit"] - 110.91) < 1e-9 and last["cum_expected"] == 75.0 and last["cum_staked"] == 300.0
    t = dict(zip(*ledger.tally(led).select("tier", "pushes")))
    assert t == {"Strong": 0, "Pass": 1}
    # force replaces the week
    led, rec = ledger.record_week(_graded([("Lean", True, 90.0, 9.0)]), 2026, 14, "xyz", force=True, path=path)
    assert rec and led.filter(pl.col("week") == 14).height == 1
