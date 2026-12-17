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


def test_key_cache_kept_until_spent_and_permissions(tmp_path):
    path = tmp_path / "k" / "key.json"
    assert odds.cached_key(path) is None
    odds.cache_key("abc123", path)
    assert odds.cached_key(path) == "abc123"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert _json.loads(path.read_text())["expires_at"] is None          # no time limit
    past = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(minutes=1)).isoformat()
    path.write_text(_json.dumps({"key": "abc123", "expires_at": past}))
    assert odds.cached_key(path) is None and not path.exists()   # old-style cache past its limit -> deleted
    path.write_text("not json")
    assert odds.cached_key(path) is None and not path.exists()   # corrupt -> deleted


def test_spent_key_is_dropped_but_env_key_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, "KEY_CACHE", tmp_path / "key.json")
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    odds.cache_key("cached")

    def out(key, path, **params):
        raise odds.OutOfCredits("Usage quota has been reached (OUT_OF_USAGE_CREDITS)")
    monkeypatch.setattr(odds, "_get", out)
    with pytest.raises(odds.OutOfCredits):
        odds._events()
    assert not (tmp_path / "key.json").exists()
    odds.cache_key("cached")
    monkeypatch.setenv("ODDS_API_KEY", "envkey")
    assert odds.drop_spent_key("envkey") is False and odds.cached_key() == "cached"


def test_key_order_env_then_cache_then_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, "KEY_CACHE", tmp_path / "key.json")
    monkeypatch.setenv("ODDS_API_KEY", "envkey")
    odds.cache_key("cachedkey")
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
    odds.cache_key("stale")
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


def test_picks_blend_market_and_model_with_best_price():
    rows = [  # player A: model likes the over; FanDuel has the better price for it
        dict(player_id="A", player_name="A", stat="receiving_yards", book="DraftKings", line=50.5, over_price=-120,
             under_price=100, book_p_over=0.53, model_proj=60.0, model_p_over=0.62),
        dict(player_id="A", player_name="A", stat="receiving_yards", book="FanDuel", line=50.5, over_price=-105,
             under_price=-115, book_p_over=0.50, model_proj=60.0, model_p_over=0.62),
        # three more players set the slate's median lean for the stat at -0.05
        *[dict(player_id=x, player_name=x, stat="receiving_yards", book="FanDuel", line=40.5, over_price=-110,
               under_price=-110, book_p_over=0.50, model_proj=40.0, model_p_over=0.45) for x in "BCD"],
    ]
    p = picks(_cmp_rows(rows), k=0.25)
    a = p.filter(pl.col("player_id") == "A").row(0, named=True)
    assert a["side"] == "Over" and a["book"] == "FanDuel" and a["n_books"] == 2
    assert abs(a["lean_adj"] - (-0.05)) < 1e-9          # median of 0.09, 0.12, -0.05, -0.05, -0.05
    # FanDuel's market chance is the other book's (DraftKings 53%), not its own
    assert abs(a["market_p"] - 0.53) < 1e-9 and abs(a["model_p"] - 0.67) < 1e-9 and abs(a["edge"] - 0.14) < 1e-9
    assert abs(a["p"] - (0.53 + 0.25 * 0.14)) < 1e-9
    assert abs(a["ev"] - 100 * (a["p"] * 100 / 105 - (1 - a["p"]))) < 1e-6
    assert "DraftKings 50.5 (-120)" in a["other_books"]
    assert a["tier"] == "Strong"                          # about +$10 per $100
    b = p.filter(pl.col("player_id") == "B").row(0, named=True)
    assert b["tier"] == "Pass" and abs(b["edge"]) < 1e-9  # after the adjustment B agrees with the book
    # a 22-pt model-market gap is too wide to trust
    rows[1]["model_p_over"] = rows[0]["model_p_over"] = 0.70
    a = picks(_cmp_rows(rows), k=0.25).filter(pl.col("player_id") == "A").row(0, named=True)
    assert a["tier"] == "Check news"


def test_picks_line_shopping_edge_without_model_opinion():
    """Model agrees with the market; one book hangs an outlier price. That price is the edge, at K = 0 too."""
    rows = [dict(player_id="A", player_name="A", stat="receptions", book=bk, line=4.5, over_price=op, under_price=up,
                 book_p_over=bp, model_proj=4.6, model_p_over=0.5)
            for bk, op, up, bp in (("DraftKings", -110, -110, 0.5), ("FanDuel", -110, -110, 0.5),
                                   ("BetMGM", -110, -110, 0.5), ("Novig", 130, -160, 0.414))]
    a = picks(_cmp_rows(rows), k=0.0).row(0, named=True)
    assert a["book"] == "Novig" and a["side"] == "Over" and abs(a["market_p"] - 0.5) < 1e-9
    assert abs(a["ev"] - 15.0) < 1e-6 and a["tier"] == "Strong" and a["price_edge"] > 0.06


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
import datetime as _dt

KICK1 = _dt.datetime(2026, 12, 11, 1, 15, tzinfo=_dt.timezone.utc)   # Thursday night
KICK2 = _dt.datetime(2026, 12, 14, 18, 0, tzinfo=_dt.timezone.utc)   # Sunday


def _picks(rows):
    """rows: (player_id, team, tier, side, line, price, ev, kickoff)"""
    return pl.DataFrame([dict(player_id=pid, player_name=pid, fantasy_pos="WR", team=tm, opponent="OPP",
                              stat="receptions", side=sd, line=ln, book="FanDuel", price=float(pr), model_proj=5.0,
                              model_p=0.6, book_p=0.5, edge=0.25, ev=ev, tier=t, commence_time=k)
                         for pid, tm, t, sd, ln, pr, ev, k in rows])


def _actual(d):
    return pl.DataFrame({"player_id": list(d), "receptions": [float(v) for v in d.values()]})


def test_ledger_grades_statuses_and_to_win():
    from src.predict import ledger
    pk = _picks([("A", "NYJ", "Strong", "Over", 4.5, -110, 20.0, KICK1),   # won
                 ("B", "NYJ", "Strong", "Under", 4.5, 150, 30.0, KICK1),   # lost
                 ("C", "NYJ", "Strong", "Over", 5.0, -110, 10.0, KICK1),   # push
                 ("D", "NYJ", "Strong", "Over", 4.5, -110, 10.0, KICK1),   # game final, no stats: void
                 ("E", "BUF", "Strong", "Over", 4.5, -110, 10.0, KICK2)])  # game not played: pending
    g = ledger.grade(pk, _actual({"A": 6, "B": 6, "C": 5}), {"NYJ", "OPP"})
    r = {x["player_id"]: x for x in g.iter_rows(named=True)}
    assert [r[k]["status"] for k in "ABCDE"] == ["won", "lost", "push", "void", "pending"]
    assert abs(r["A"]["to_win"] - 90.909) < 1e-2 and r["B"]["to_win"] == 150.0
    assert abs(r["A"]["profit"] - 90.909) < 1e-2 and r["B"]["profit"] == -100 and r["C"]["profit"] == 0
    assert r["D"]["profit"] is None and r["E"]["profit"] is None and r["E"]["won"] is None


def test_ledger_locks_at_kickoff_and_tracks_weekly_and_lifetime_ev(tmp_path):
    from src.predict import ledger
    path = tmp_path / "ledger.parquet"
    thu = _dt.datetime(2026, 12, 11, 5, tzinfo=_dt.timezone.utc)
    pk = _picks([("A", "NYJ", "Strong", "Over", 4.5, -110, 20.0, KICK1),
                 ("E", "BUF", "Strong", "Over", 4.5, -110, 10.0, KICK2)])
    led = ledger.record_week(pk, _actual({"A": 6}), {"NYJ", "OPP"}, 2026, 14, "v1", now=thu, path=path)
    w = ledger.running(led).row(0, named=True)
    assert (w["picks"], w["wins"], w["pending"], w["ev"], w["staked"]) == (2, 1, 1, 30.0, 100.0)
    # Saturday: new lines move both picks. A (kicked off) stays as recorded; E (not yet) is refreshed
    sat = _dt.datetime(2026, 12, 13, 12, tzinfo=_dt.timezone.utc)
    pk2 = _picks([("A", "NYJ", "Lean", "Under", 5.5, -110, 5.0, KICK1),
                  ("E", "BUF", "Strong", "Over", 3.5, 120, 25.0, KICK2)])
    led = ledger.record_week(pk2, _actual({"A": 6}), {"NYJ", "OPP"}, 2026, 14, "v2", now=sat, path=path)
    r = {x["player_id"]: x for x in led.iter_rows(named=True)}
    assert (r["A"]["tier"], r["A"]["side"], r["A"]["code_version"]) == ("Strong", "Over", "v1")
    assert (r["E"]["line"], r["E"]["price"], r["E"]["status"]) == (3.5, 120.0, "pending")
    # Monday: E's game is final and E lost; week 15 adds a void (doesn't count) and a win
    mon = _dt.datetime(2026, 12, 15, 12, tzinfo=_dt.timezone.utc)
    led = ledger.record_week(pk2, _actual({"A": 6, "E": 2}), {"NYJ", "OPP", "BUF"}, 2026, 14, "v3", now=mon, path=path)
    k3 = _dt.datetime(2026, 12, 21, 18, tzinfo=_dt.timezone.utc)
    pk15 = _picks([("F", "KC", "Strong", "Over", 4.5, 100, 40.0, k3), ("G", "KC", "Strong", "Over", 4.5, -110, 99.0, k3)])
    led = ledger.record_week(pk15, _actual({"F": 7}), {"KC", "OPP"}, 2026, 15, "v3", now=mon, path=path)
    run = ledger.running(led)
    assert run["ev"].to_list() == [45.0, 40.0] and run["cum_ev"].to_list() == [45.0, 85.0]
    t = run.row(-1, named=True)
    assert (t["cum_wins"], t["cum_losses"], t["cum_pending"], t["cum_staked"]) == (2, 1, 0, 300.0)
    assert abs(t["cum_profit"] - (90.909 - 100 + 100)) < 1e-2
    assert run["void"].to_list() == [0, 1] and run["picks"].to_list() == [2, 1]
    # force rebuilds the week from the current picks
    led = ledger.record_week(pk2, _actual({"A": 6, "E": 2}), {"NYJ", "OPP", "BUF"}, 2026, 14, "v4", force=True,
                             now=mon, path=path)
    assert led.filter((pl.col("week") == 14) & (pl.col("player_id") == "A"))["tier"].item() == "Lean"


# --- calibration and closing line value ------------------------------------------------------------
def _pull(fetched, rows, kick=KICK2):
    """rows: (player, stat, line, over_price, under_price) at FanDuel"""
    out = []
    for name, stat, line, op, up in rows:
        for side, price in (("Over", op), ("Under", up)):
            out.append(dict(event_id="e1", commence_time=kick, home_team="BUF", away_team="NYJ", bookmaker="fanduel",
                            book="FanDuel", market="m", stat=stat, player_name=name, side=side, price=price,
                            point=line, fetched_at=fetched))
    return pl.DataFrame(out)


def test_clv_line_and_price_moves():
    from src.eval import market
    t1 = _dt.datetime(2026, 12, 10, 12, tzinfo=_dt.timezone.utc)
    t2 = _dt.datetime(2026, 12, 14, 15, tzinfo=_dt.timezone.utc)
    late = _dt.datetime(2026, 12, 14, 19, tzinfo=_dt.timezone.utc)      # after kickoff: ignored
    pulls = pl.concat([
        _pull(t1, [("Al", "receptions", 4.5, -110, -110), ("Bo", "receptions", 4.5, -110, -110),
                   ("Cy", "receptions", 4.5, -110, -110), ("Di", "receptions", 4.5, -110, -110)]),
        _pull(t2, [("Al", "receptions", 3.5, -110, -110),      # under pick: line dropped -> beat close
                   ("Bo", "receptions", 4.5, -140, 115),       # over pick: same line, over got pricier -> beat
                   ("Cy", "receptions", 5.5, -110, -110)]),    # under pick: line rose -> lost to close
        _pull(late, [("Di", "receptions", 9.5, -110, -110)])])  # Di only seen once before kickoff
    hist = market.line_history(pulls)
    pk = pl.DataFrame({"player_name": ["Al", "Bo", "Cy", "Di"], "stat": ["receptions"] * 4,
                       "book": ["FanDuel"] * 4, "side": ["Under", "Over", "Under", "Over"]})
    r = {x["player_name"]: x for x in market.with_clv(pk, hist).iter_rows(named=True)}
    assert (r["Al"]["clv_line"], r["Al"]["beat_close"]) == (1.0, True)
    assert r["Bo"]["clv_line"] == 0 and r["Bo"]["clv_p"] > 0.05 and r["Bo"]["beat_close"] is True
    assert (r["Cy"]["clv_line"], r["Cy"]["beat_close"]) == (-1.0, False)
    assert r["Di"]["pulls"] == 1 and r["Di"]["beat_close"] is None
    s = market.clv_summary(pl.DataFrame([r[k] for k in r]).with_columns(pl.lit("Strong").alias("tier")))
    assert (s["tracked"].item(), s["moved"].item(), s["toward_pick"].item()) == (3, 3, 2)


def test_calibration_and_blend_fit():
    import numpy as np
    from src.eval import market
    rng = np.random.default_rng(0)
    n = 2000
    book = rng.uniform(0.35, 0.65, n)
    model = np.clip(book + rng.normal(0, 0.12, n), 0.05, 0.95)          # model = book + pure noise
    won = rng.uniform(size=n) < book                                      # outcomes follow the book
    led = pl.DataFrame({"model_p": model, "book_p": book, "status": np.where(won, "won", "lost")})
    cal = market.calibration(led)
    assert cal["bets"].sum() == n and cal["won"].is_not_null().all()
    fit = market.fit_blend(led)
    assert fit["model_share"] is None or fit["model_share"] < 0.2        # learns to trust the book
    assert fit["loss_book"] < fit["loss_model"]
    assert market.fit_blend(led.head(100)) is None


def test_learned_k_follows_results_and_is_held_by_prior():
    import numpy as np
    from src.eval import market
    rng = np.random.default_rng(3)
    n = 3000
    book = rng.uniform(0.4, 0.6, n)
    model = np.clip(book + rng.normal(0, 0.15, n), 0.05, 0.95)

    def led(truth):
        won = rng.uniform(size=n) < truth
        return pl.DataFrame({"model_p": model, "book_p": book, "status": np.where(won, "won", "lost")})

    follow_book = market.learned_k(led(book), prior=0.25)
    follow_model = market.learned_k(led(model), prior=0.25)
    assert follow_book["k_fit"] < 0.15 and follow_model["k_fit"] > 0.8
    assert follow_book["k"] < 0.25 < follow_model["k"] < follow_model["k_fit"]   # pulled toward the prior
    assert market.learned_k(None)["k"] == 0.25


def test_team_names_prefer_the_schedule_abbreviation():
    from src.ingest.odds import team_names
    rows = [("Los Angeles Rams", "LA"), ("Los Angeles Rams", "LAR"), ("San Francisco 49ers", "SF")]
    assert team_names(rows, {"SF", "LA"}) == {"Los Angeles Rams": "LA", "San Francisco 49ers": "SF"}
    assert team_names(rows[::-1], {"SF", "LA"})["Los Angeles Rams"] == "LA"
    assert team_names(rows, {"SF", "LAR"})["Los Angeles Rams"] == "LAR"
