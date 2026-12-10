"""Score a logged week once its games are in the database.

    python -m scripts.score_week [--season 2026 --week 13] [--no-update]

Writes predictions/scored/<season>_wk<WW>.parquet and refreshes reports/live_scores.md, which
summarizes every scored week so far, including how the context model's rankings compare with the
FantasyPros expert consensus. If sportsbook props were archived for the week (make lines), it also
grades the lines against the model (data/processed/lines_scored/, summary in reports/live_props.md).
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
    score_props(season, week, r["rows"])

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
        f"{ecr_section(rows)}"
    )


def ecr_section(rows: pl.DataFrame) -> str:
    """Rankings vs FantasyPros expert consensus, on the players both ranked (context model only)."""
    if "ecr_pos_rank" not in rows.columns:
        return ""
    both = rows.filter((pl.col("model") == "gbm_context") & ~pl.col("did_not_play") & pl.col("ecr_pos_rank").is_not_null())
    if both.height == 0:
        return ""
    ecr = both.with_columns(pl.lit("fantasypros_ecr").alias("model"), (-pl.col("ecr_pos_rank")).cast(pl.Float64).alias("pred"))
    pw = position_week_metrics(pl.concat([both, ecr], how="diagonal_relaxed"))
    return ("\n## Rankings vs FantasyPros expert consensus\n\nSame players (ranked by both), per position-week. "
            "MAE doesn't apply to a rank, so compare spearman and top_n_hit.\n\n"
            f"{md_table(summarize(pw).select('model', 'position_weeks', 'spearman', 'top_n_hit'))}\n")


def score_props(season: int, week: int, rows: pl.DataFrame) -> None:
    """Grade archived sportsbook props and the model's projections of the same stats."""
    from src.ingest.odds import load_props
    from src.predict.lines import compare, score_lines
    from src.config import PROCESSED
    from src.scoring import STATS
    props = load_props(season, week)
    if props is None:
        return
    resid_p = ROOT / "reports" / "data" / "residuals_half_ppr.parquet"
    resid = pl.read_parquet(resid_p) if resid_p.exists() else None
    logged = rows.filter(pl.col("model") == "gbm_context")
    played = rows.filter(~pl.col("did_not_play") & (pl.col("model") == "gbm_context"))
    actual = played.select("player_id", *[pl.col(f"actual__{s}").alias(s) for s in STATS])
    graded = score_lines(compare(logged, props, resid, "gbm_context"), actual)
    d = PROCESSED / "lines_scored"
    d.mkdir(parents=True, exist_ok=True)
    graded.write_parquet(d / f"{season}_wk{week:02d}.parquet")
    allg = pl.concat([pl.read_parquet(f) for f in sorted(d.glob("*.parquet"))], how="diagonal_relaxed")

    def summary(df, by):
        return df.group_by(by).agg(
            pl.len().alias("props"), pl.col("line_abs_err").mean().round(2).alias("book_line_mae"),
            pl.col("model_abs_err").mean().round(2).alias("model_mae"),
            pl.col("lean_correct").mean().round(3).alias("model_lean_hit_rate"),
            pl.col("lean_correct").filter(pl.col("edge").abs() >= 0.05).mean().round(3).alias("hit_rate_edge_5pct+"),
            (pl.col("edge").abs() >= 0.05).sum().alias("props_edge_5pct+")).sort(by)

    (ROOT / "reports" / "live_props.md").write_text(
        "# Sportsbook props vs the context model\n\n"
        "Lines are the last DraftKings / FanDuel pull before each game. `book_line_mae` treats the line as a "
        "projection. `model_lean_hit_rate` is how often the actual result landed on the side of the line the model "
        "leaned to (50% is a coin flip; about 52.4% breaks even at -110). Pushes are excluded.\n\n"
        f"## By stat\n\n{md_table(summary(allg, ['stat']))}\n\n## By book\n\n{md_table(summary(allg, ['book']))}\n")
    print("props graded:", graded.height)


if __name__ == "__main__":
    main()
