"""Project-wide paths and settings. Everything else imports from here."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
DB_DIR = DATA / "db"
DB_PATH = DB_DIR / "nfl.duckdb"
PREDICTIONS = ROOT / "predictions"

FIRST_SEASON = 2018
SKILL_POSITIONS = ("QB", "RB", "WR", "TE")

# Scoring: all three formats are computed; DEFAULT_SCORING picks the model target.
SCORING_FORMATS = ("ppr", "half_ppr", "std")
DEFAULT_SCORING = "ppr"

for _p in (RAW, PROCESSED, DB_DIR, PREDICTIONS):
    _p.mkdir(parents=True, exist_ok=True)


def current_season() -> int:
    import nflreadpy as nfl

    return int(nfl.get_current_season())
