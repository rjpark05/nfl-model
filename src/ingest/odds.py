"""Sportsbook and exchange player props (10 books, see BOOKMAKERS) from The Odds API (https://the-odds-api.com).

API key: ODDS_API_KEY if set; otherwise a key cached by an earlier run (see KEY_CACHE); otherwise
make lines asks for one in the terminal and caches it. The cached key is kept until it runs out of
credits or the API rejects it; then it's dropped and the next make lines asks again. The cache lives
outside the repo, readable only by you. Clear it sooner with make lines FORGET_KEY=1.
Each pull is archived to data/raw/odds_props/season=YYYY/week=WW/<UTC time>.parquet (gitignored).
Like FantasyPros weekly rankings, props are a current-only snapshot: history exists only from the
first pull on, so archive every week you want to compare.

Cost on The Odds API: /events is free; each game costs (markets returned x regions) credits per pull, about 16 games x 7
markets = 112 credits for a full week with the default markets. The free plan has 500 a month.
"""
from __future__ import annotations

import datetime as dt
import getpass
import json
import logging
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl

from src.config import RAW

log = logging.getLogger(__name__)

API = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
# Up to 10 bookmakers cost the same credits as one region, from any region. Sportsbooks with props on
# the free plan, two lower-vig books (sharper prices), and two exchanges / prediction markets (no
# bookmaker margin, priced by other bettors). The spread of prices across them is the market consensus
# every price is checked against. Override with ODDS_BOOKS=key1,key2,... (each 10 more = another region).
BOOKMAKERS = tuple(b for b in os.environ.get("ODDS_BOOKS", "").split(",") if b) or (
    "draftkings", "fanduel", "betmgm", "espnbet", "betrivers", "hardrockbet",
    "betonlineag", "lowvig", "novig", "kalshi")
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


KEY_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "nfl-model" / "odds_api_key.json"


class MissingKey(RuntimeError):
    """No usable key: none set, none cached, and no terminal to ask in (or the key was rejected)."""


class KeyRejected(RuntimeError):
    """The API refused the key (wrong, deactivated)."""


class OutOfCredits(RuntimeError):
    """The key is valid but this month's credits are used up."""


def cached_key(path: Path | None = None) -> str | None:
    """The cached key; an unreadable cache, or one with a time limit that has passed, is deleted."""
    path = path or KEY_CACHE
    try:
        data = json.loads(path.read_text())
        exp = data.get("expires_at")   # caches written before keys were kept until spent had a time limit
        if data["key"] and (exp is None or dt.datetime.fromisoformat(exp) > dt.datetime.now(dt.timezone.utc)):
            return data["key"]
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError):
        pass
    forget_key(path)
    return None


def cache_key(key: str, path: Path | None = None) -> None:
    """Store the key, in a file only the current user can read, until it's spent or rejected."""
    path = path or KEY_CACHE
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"key": key, "expires_at": None}, f)
    os.chmod(path, 0o600)


def forget_key(path: Path | None = None) -> None:
    (path or KEY_CACHE).unlink(missing_ok=True)


def drop_spent_key(key: str) -> bool:
    """Forget a cached key once it's out of credits, so the next run asks for one. ODDS_API_KEY is
    left alone (it isn't ours to forget). Returns whether the cache was cleared."""
    if key and key == os.environ.get("ODDS_API_KEY", "").strip():
        return False
    if cached_key() == key:
        forget_key()
        return True
    return False


def prompt_key() -> str:
    """Ask for the key and cache it until it's spent. Needs an interactive terminal."""
    if not sys.stdin.isatty():
        raise MissingKey("no Odds API key: set ODDS_API_KEY or run make lines in a terminal to enter one "
                         "(free key from https://the-odds-api.com)")
    key = ""
    while not key:
        key = getpass.getpass("Odds API key (input hidden): ").strip()
    cache_key(key)
    print(f"Key saved in {KEY_CACHE} until it runs out of credits (make lines FORGET_KEY=1 removes it sooner)")
    return key


def api_key() -> tuple[str, str]:
    """(key, source): ODDS_API_KEY, then the cached key, then ask. source is env/cache/prompt."""
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if key:
        return key, "env"
    key = cached_key()
    if key:
        return key, "cache"
    return prompt_key(), "prompt"


def _get(key: str, path: str, **params) -> tuple[object, dict]:
    q = urllib.parse.urlencode({"apiKey": key, **params})
    req = urllib.request.Request(f"{API}{path}?{q}", headers={"User-Agent": "nfl-model"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            usage = {k: r.headers.get(k) for k in ("x-requests-remaining", "x-requests-used", "x-requests-last")}
            return json.loads(r.read()), usage
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read() or b"{}")
        except ValueError:
            body = {}
        msg = f"{body.get('message') or e.reason} ({body.get('error_code') or e.code})"
        if "USAGE" in str(body.get("error_code", "")).upper() or "quota" in msg.lower():
            raise OutOfCredits(msg) from None
        if e.code == 401:
            raise KeyRejected(msg) from None
        raise


def _events() -> tuple[str, list, dict]:
    """Resolve a working key with the /events call (it costs no credits). A rejected cached key is
    dropped and you're asked for another once; a rejected ODDS_API_KEY or typed key stops here."""
    for attempt in range(2):
        key, source = api_key()
        try:
            events, usage = _get(key, "/events")
            return key, events, usage
        except OutOfCredits:
            drop_spent_key(key)
            raise
        except KeyRejected as e:
            if source == "env":
                raise MissingKey(f"ODDS_API_KEY was rejected: {e}") from None
            forget_key()
            if source == "prompt" or attempt:
                raise MissingKey(f"that key was rejected: {e}") from None
            log.warning("cached Odds API key was rejected (%s); asking for a new one", e)
    raise AssertionError("unreachable")


def odds_dir(season: int, week: int) -> Path:
    return RAW / "odds_props" / f"season={season}" / f"week={week:02d}"


def team_names(rows, teams: set[str]) -> dict[str, str]:
    """Full team name -> abbreviation. Some names carry more than one abbreviation (the Rams are both
    LA and LAR in the teams table); prefer the one the schedule uses, so those games aren't dropped."""
    names: dict[str, str] = {}
    for name, abbr in rows:
        if name not in names or (abbr in teams and names[name] not in teams):
            names[name] = abbr
    return names


def fetch_props(season: int, week: int, games: pl.DataFrame, markets: list[str] | None = None) -> tuple[Path | None, dict]:
    """Pull props for the week's games that haven't started. games: team_game rows for the week
    (home team rows: team, opponent, kickoff_utc). Returns (archived file, API usage headers)."""
    markets = markets or list(MARKETS)
    from src.features.data import query
    wanted = {(r["team"], r["opponent"]) for r in games.iter_rows(named=True)}
    names = team_names(query("select team_name, team_abbr from raw_teams").iter_rows(), {t for g in wanted for t in g})
    key, events, usage = _events()
    lo, hi = games["kickoff_utc"].min() - dt.timedelta(days=1), games["kickoff_utc"].max() + dt.timedelta(days=1)
    rows = []
    fetched = dt.datetime.now(dt.timezone.utc)
    for ev in events:
        start = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        home, away = names.get(ev["home_team"]), names.get(ev["away_team"])
        if not (lo <= start <= hi) or start <= fetched:
            continue
        if (home, away) not in wanted:
            log.warning("skipping %s @ %s: no matching game on this week's schedule", ev["away_team"], ev["home_team"])
            continue
        try:
            data, usage = _get(key, f"/events/{ev['id']}/odds", markets=",".join(markets),
                               bookmakers=",".join(BOOKMAKERS), oddsFormat="american")
        except OutOfCredits as e:
            drop_spent_key(key)
            if not rows:
                raise
            log.warning("out of Odds API credits (%s); saving the games pulled so far", e)
            break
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
    if str(usage.get("x-requests-remaining", "")).strip() in ("0", "0.0"):
        drop_spent_key(key)
    if not rows:
        log.warning("no props returned for %s wk%s (games may have started, or books haven't posted yet)", season, week)
        return None, usage
    path = odds_dir(season, week) / f"{fetched:%Y%m%dT%H%M%SZ}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)
    return path, usage


def load_pulls(season: int, week: int) -> pl.DataFrame | None:
    """Every archived pull for the week, as pulled (one row per prop per pull)."""
    files = sorted(odds_dir(season, week).glob("*.parquet"))
    if not files:
        return None
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")


def load_props(season: int, week: int) -> pl.DataFrame | None:
    """Every archived pull for the week, keeping each prop's latest pull before its game started."""
    df = load_pulls(season, week)
    if df is None:
        return None
    df = df.filter(pl.col("fetched_at") < pl.col("commence_time"))
    key = ["event_id", "bookmaker", "market", "player_name", "side"]
    return df.sort("fetched_at").group_by(key, maintain_order=True).last()
