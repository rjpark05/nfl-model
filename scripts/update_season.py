"""Refresh one season (default: current) and rebuild DuckDB. Also the one command for adding a new season.

    python -m scripts.update_season [--season 2027]
"""
import argparse
import json

from scripts._common import setup_logging
from src.config import current_season
from src.ingest import sources


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int, default=None)
    a = p.parse_args()
    season = a.season or current_season()
    print(json.dumps(sources.ingest_season(season, force=True), indent=1))
    sources.ingest_reference()
    sources.ingest_ff_rankings_week()
    from src.ingest.build_db import build
    build()


if __name__ == "__main__":
    main()
