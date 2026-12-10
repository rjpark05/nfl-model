"""Backfill raw data for FIRST_SEASON..current season, then rebuild DuckDB.

    python -m scripts.backfill [--start 2018] [--end 2026] [--force] [--no-db]
"""
import argparse
import json

from scripts._common import setup_logging
from src.config import FIRST_SEASON, current_season
from src.ingest import sources


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=FIRST_SEASON)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--force", action="store_true", help="re-download finished seasons too")
    p.add_argument("--no-db", action="store_true")
    a = p.parse_args()
    end = a.end or current_season()
    report = {}
    for season in range(a.start, end + 1):
        report[season] = sources.ingest_season(season, force=a.force)
    sources.ingest_reference()
    sources.ingest_ff_rankings_week()
    print(json.dumps({s: {k: v for k, v in r.items() if v != "ok"} for s, r in report.items()}, indent=1))
    if not a.no_db:
        from src.ingest.build_db import build
        build()


if __name__ == "__main__":
    main()
