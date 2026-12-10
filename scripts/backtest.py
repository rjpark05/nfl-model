"""Walk-forward backtest of every model; prints results and saves them.

    python -m scripts.backtest [--start 2019] [--format half_ppr]

Writes data/processed/backtest/*.parquet (full predictions), plus reports/backtest_<format>.md and
the small summary tables in reports/data/ (both committed: results are tracked over time and the
dashboard works from a fresh clone).
"""
import argparse

import polars as pl

from scripts._common import md_table, setup_logging
from src.config import PROCESSED, ROOT
from src.eval.backtest import default_targets, make_dataset, walk_forward
from src.eval.metrics import position_week_metrics, stat_errors, summarize
from src.features.data import player_games
from src.models.stat_averages import all_average_models
from src.scoring import DEFAULT_FORMAT, FORMATS


def export_summaries(pw: pl.DataFrame, se: pl.DataFrame, fmt: str) -> None:
    """Small committed copies of the backtest metrics, read by the dashboard."""
    d = ROOT / "reports" / "data"
    d.mkdir(parents=True, exist_ok=True)
    pw.write_parquet(d / f"backtest_position_week_{fmt}.parquet")
    se.write_parquet(d / f"backtest_stat_errors_{fmt}.parquet")


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=2019, help="first season to evaluate (earlier seasons are history only)")
    p.add_argument("--format", default=DEFAULT_FORMAT, choices=FORMATS)
    a = p.parse_args()

    pg = player_games()
    targets = default_targets(pg, a.start)
    data = make_dataset(pg, targets, a.format)
    preds = walk_forward(data, all_average_models(), targets, a.format)
    pw = position_week_metrics(preds)
    se = stat_errors(preds)

    out = PROCESSED / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    preds.write_parquet(out / f"predictions_{a.format}.parquet")
    pw.write_parquet(out / f"position_week_metrics_{a.format}.parquet")
    export_summaries(pw, se, a.format)

    overall = summarize(pw).sort("mae")
    by_pos = summarize(pw, ["fantasy_pos"]).pivot(on="model", index="fantasy_pos", values="mae")
    by_season = summarize(pw, ["season"]).pivot(on="model", index="season", values="mae").sort("season")
    stat_mae = se.pivot(on="model", index=["fantasy_pos", "stat", "actual_mean"], values="mae")

    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    print("FANTASY POINTS", overall, "MAE by position", by_pos, "MAE by season", by_season,
          "STAT MAE (per player-game)", stat_mae, sep="\n\n")

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / f"backtest_{a.format}.md").write_text(
        f"# Walk-forward backtest ({a.format})\n\n"
        f"Target weeks: {targets[0]} to {targets[-1]} (regular season, {len(targets)} weeks). "
        f"Universe: players who played that week and have at least one prior game "
        f"({preds.filter(pl.col('model') == preds['model'][0]).height:,} player-games). "
        f"Fantasy-point metrics are computed per position-week, then averaged. Points come from the "
        f"projected stat line.\n\n"
        f"## Fantasy points\n\n{md_table(overall)}\n\n## Fantasy-point MAE by position\n\n{md_table(by_pos)}\n\n"
        f"## Fantasy-point MAE by season\n\n{md_table(by_season)}\n\n"
        f"## Stat MAE by position (per player-game)\n\n{md_table(stat_mae)}\n"
    )


if __name__ == "__main__":
    main()
