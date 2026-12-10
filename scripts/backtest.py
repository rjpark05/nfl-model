"""Run the walk-forward backtest and print/save the results.

    python -m scripts.backtest [--start 2019] [--target fp_ppr]

Writes data/processed/backtest/{predictions,position_week_metrics}.parquet and
reports/backtest_<target>.md (committed, so results are tracked over time).
"""
import argparse

import polars as pl

from scripts._common import setup_logging
from src.config import PROCESSED, ROOT
from src.eval.backtest import default_targets, make_dataset, walk_forward
from src.eval.metrics import position_week_metrics, summarize
from src.features.data import player_games
from src.models.baselines import LastN, SeasonToDate


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=2019, help="first season to evaluate (earlier seasons are history only)")
    p.add_argument("--target", default="fp_ppr", choices=["fp_ppr", "fp_half_ppr", "fp_std"])
    a = p.parse_args()

    pg = player_games()
    targets = default_targets(pg, a.start)
    data = make_dataset(pg, targets, a.target)
    models = [LastN(3, a.target), LastN(5, a.target), SeasonToDate(a.target)]
    preds = walk_forward(data, models, targets)
    pw = position_week_metrics(preds)

    out = PROCESSED / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    preds.write_parquet(out / f"predictions_{a.target}.parquet")
    pw.write_parquet(out / f"position_week_metrics_{a.target}.parquet")

    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    overall = summarize(pw)
    by_pos = summarize(pw, ["fantasy_pos"])
    by_season = summarize(pw, ["season"]).pivot(on="model", index="season", values="mae").sort("season")
    print(overall, by_pos, "MAE by season", by_season, sep="\n\n")

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    def md(df: pl.DataFrame) -> str:
        cols = df.columns
        rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.iter_rows()]
        return "\n".join(rows)
    (reports / f"backtest_{a.target}.md").write_text(
        f"# Walk-forward backtest: {a.target}\n\n"
        f"Target weeks: {targets[0]} to {targets[-1]} (regular season, {len(targets)} weeks). "
        f"Universe: players who played that week and have at least one prior game. "
        f"Metrics are computed per position-week, then averaged.\n\n"
        f"## Overall\n\n{md(overall)}\n\n## By position\n\n{md(by_pos)}\n\n## MAE by season\n\n{md(by_season)}\n"
    )


if __name__ == "__main__":
    main()
