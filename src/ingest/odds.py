"""Sportsbook player props (DraftKings, FanDuel) from The Odds API (https://the-odds-api.com).

Needs an API key in the ODDS_API_KEY environment variable (the free plan is enough for weekly pulls).
Each pull is archived to data/raw/odds_props/season=YYYY/week=WW/<UTC time>.parquet (gitignored).
Like FantasyPros weekly rankings, props are a current-only snapshot: history exists only from the
first pull on, so archive every week you want to compare.

Cost on The Odds API: each game costs (number of markets) credits per pull, about 16 games x 7
markets = 112 credits for a full week with the default markets. The free plan has 500 a month.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl

from src.config import RAW

log = logging.getLogger(__name__)

API = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
BOOKMAKERS = ("draftkings", "fanduel")
# Odds API market key -> our stat name (src.scoring.STATS)
MARKETS = {
    "player_pass_yds": "passing_yards",
    "player_pass_tds": "passing_tds",
    "player_pass_attempts": "attempts",
    "player_rush_yds": "rushing_yards",
    "player_rush_attempts": "carries",
    "player_receptions": "receptions",
    "player_reception_yds": "receiving_yards",
}
OPTIONAL_MARKETS = {"player_pass_completions": "completions", "player_pass_interceptions": "passing_interceptions"}


class MissingKey(RuntimeError):
    pass


def api_key() -> str:
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key:
        raise MissingKey("set ODDS_API_KEY (free key from https://the-odds-api.com) to fetch sportsbook lines")
    return key


def _get(path: str, **params) -> tuple[object, dict]:
    q = urllib.parse.urlencode({"apiKey": api_key(), **params})
    req = urllib.request.Request(f"{API}{path}?{q}", headers={"User-Agent": "nfl-model"})
    with urllib.request.urlopen(req, timeout=30) as r:
        usage = {k: r.headers.get(k) for k in ("x-requests-remaining", "x-requests-used", "x-requests-last")}
        return json.loads(r.read()), usage


def odds_dir(season: int, week: int) -> Path:
    return RAW / "odds_props" / f"season={season}" / f"week={week:02d}"


def fetch_props(season: int, week: int, games: pl.DataFrame, markets: list[str] | None = None) -> tuple[Path | None, dict]:
    """Pull props for the week's games that haven't started. games: team_game rows for the week
    (home team rows: team, opponent, kickoff_utc). Returns (archived file, API usage headers)."""
    markets = markets or list(MARKETS)
    from src.features.data import query
    names = dict(query("select team_name, team_abbr from raw_teams").iter_rows())
    events, usage = _get("/events")
    wanted = {(r["team"], r["opponent"]) for r in games.iter_rows(named=True)}
    lo, hi = games["kickoff_utc"].min() - dt.timedelta(days=1), games["kickoff_utc"].max() + dt.timedelta(days=1)
    rows = []
    fetched = dt.datetime.now(dt.timezone.utc)
    for ev in events:
        start = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        home, away = names.get(ev["home_team"]), names.get(ev["away_team"])
        if not (lo <= start <= hi) or (home, away) not in wanted or start <= fetched:
            continue
        data, usage = _get(f"/events/{ev['id']}/odds", regions="us", markets=",".join(markets),
                           bookmakers=",".join(BOOKMAKERS), oddsFormat="american")
        for b in data.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    if o.get("point") is None:
                        continue
                    rows.append(dict(season=season, week=week, event_id=ev["id"], commence_time=start,
                                     home_team=home, away_team=away, bookmaker=b["key"], book=b["title"],
                                     market=m["key"], stat={**MARKETS, **OPTIONAL_MARKETS}.get(m["key"]),
                                     player_name=o.get("description"), side=o.get("name"),
                                     price=int(o["price"]), point=float(o["point"]),
                                     last_update=m.get("last_update"), fetched_at=fetched))
    if not rows:
        log.warning("no props returned for %s wk%s (games may have started, or books haven't posted yet)", season, week)
        return None, usage
    path = odds_dir(season, week) / f"{fetched:%Y%m%dT%H%M%SZ}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)
    return path, usage


def load_props(season: int, week: int) -> pl.DataFrame | None:
    """Every archived pull for the week, keeping each prop's latest pull before its game started."""
    files = sorted(odds_dir(season, week).glob("*.parquet"))
    if not files:
        return None
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    df = df.filter(pl.col("fetched_at") < pl.col("commence_time"))
    key = ["event_id", "bookmaker", "market", "player_name", "side"]
    return df.sort("fetched_at").group_by(key, maintain_order=True).last()
