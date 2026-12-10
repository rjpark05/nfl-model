"""Score a logged week once its games are in the database.

    python -m scripts.score_week [--season 2026 --week 13] [--no-update]

Writes predictions/scored/<season>_wk<WW>.parquet and refreshes reports/live_scores.md, which
summarizes every scored week so far.
"""
import argparse

import nflreadpy as nfl
import polars as pl

from scripts._common import md_table, setup_logging
from src.config import PREDICTIONS, ROOT, current_season
from src.eval.metrics import position_week_metrics, summarize
from src.predict.weekly import score_week


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int)
    p.add_argument("--week", type=int, help="default: last week")
    p.add_argument("--no-update", action="store_true")
    a = p.parse_args()
    season = a.season or current_season()
    week = a.week or int(nfl.get_current_week()) - 1
    if not a.no_update:
        from src.ingest import sources
        from src.ingest.build_db import build
        sources.ingest_season(season, force=True)
        build()

    r = score_week(season, week)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    print(f"{season} week {week}", summarize(r["position_week"]).sort("mae"), r["dnp"].sort("model"), sep="\n\n")

    # Cumulative report over every scored week
    files = sorted((PREDICTIONS / "scored").glob("*.parquet"))
    rows = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    pw = position_week_metrics(rows.filter(~pl.col("did_not_play")))
    weeks = rows.select("season", "week").unique().sort("season", "week")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "live_scores.md").write_text(
        "# Live prediction log: scored weeks\n\n"
        f"Weeks scored: {', '.join(f'{s} wk{w}' for s, w in weeks.iter_rows())}. "
        "Only predictions logged before kickoff are included. Players who were projected but didn't "
        "play are excluded from the metrics and counted separately below.\n\n"
        f"## All scored weeks\n\n{md_table(summarize(pw).sort('mae'))}\n\n"
        f"## By week\n\n{md_table(summarize(pw, ['season', 'week']).pivot(on='model', index=['season', 'week'], values='mae'))}\n\n"
        f"## Projected but did not play\n\n"
        f"{md_table(rows.group_by('model').agg(pl.col('did_not_play').sum().alias('players')).sort('model'))}\n"
    )


if __name__ == "__main__":
    main()
