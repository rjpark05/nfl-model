"""Pull player props from 10 books and exchanges for a week's games that haven't started.

    python -m scripts.fetch_lines [--season 2026 --week 14] [--extra-markets] [--forget-key]

Uses ODDS_API_KEY if set, else a key cached by an earlier run, else asks for the key. A cached key is
kept until it runs out of credits, then forgotten so the next run asks again (see src/ingest/odds.py).

Archives to data/raw/odds_props/ (gitignored). The dashboard's Sportsbook tab compares them with the
logged projections; make score grades both once the games are played. Best run close to kickoff
(lines move during the week), e.g. right after make predict-refresh.
"""
import argparse

import nflreadpy as nfl
import polars as pl

from scripts._common import setup_logging
from src.config import current_season
from src.features.data import query
from src.ingest.odds import KEY_CACHE, MARKETS, OPTIONAL_MARKETS, MissingKey, OutOfCredits, fetch_props, forget_key


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int)
    p.add_argument("--week", type=int)
    p.add_argument("--extra-markets", action="store_true",
                   help=f"also pull {', '.join(OPTIONAL_MARKETS)} (costs more API credits)")
    p.add_argument("--forget-key", action="store_true", help="delete the cached API key and exit")
    a = p.parse_args()
    if a.forget_key:
        forget_key()
        print(f"removed cached key ({KEY_CACHE})")
        return
    season = a.season or current_season()
    week = a.week or int(nfl.get_current_week())
    games = query(f"""
        select team, opponent, strptime(gameday || ' ' || gametime, '%Y-%m-%d %H:%M') kickoff_et
        from team_game where season = {season} and week = {week} and is_home = 1
    """).with_columns(pl.col("kickoff_et").dt.replace_time_zone("America/New_York")
                      .dt.convert_time_zone("UTC").alias("kickoff_utc"))
    markets = list(MARKETS) + (list(OPTIONAL_MARKETS) if a.extra_markets else [])
    try:
        path, usage = fetch_props(season, week, games, markets)
    except MissingKey as e:
        raise SystemExit(str(e))
    except OutOfCredits as e:
        raise SystemExit(f"out of Odds API credits: {e}. The cached key was removed; the next make lines will "
                         "ask for a key (credits on the free plan reset monthly).")
    except KeyboardInterrupt:
        raise SystemExit("\ncancelled")
    print(f"saved {path}" if path else "nothing saved")
    print(f"Odds API credits: used {usage.get('x-requests-used')}, remaining {usage.get('x-requests-remaining')}")
    if str(usage.get("x-requests-remaining", "")).strip() in ("0", "0.0"):
        print("That was the key's last credit: it was removed from the cache, and the next make lines will ask for a key.")


if __name__ == "__main__":
    main()
