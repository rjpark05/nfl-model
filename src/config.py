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

# Scoring formats and weights live in src/scoring.py (default: half-PPR).

# Model headlined in weekly output (every model is still logged). Chosen by backtest: see reports/.
# gbm_context beat avg_ewm on the 2024+ holdout (fantasy-point MAE and rank correlation, 95% CIs clear of 0).
PRIMARY_MODEL = "gbm_context"

for _p in (RAW, PROCESSED, DB_DIR, PREDICTIONS):
    _p.mkdir(parents=True, exist_ok=True)


def current_season() -> int:
    import nflreadpy as nfl

    return int(nfl.get_current_season())
