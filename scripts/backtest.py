"""Walk-forward backtest of every model; prints results and saves them.

    python -m scripts.backtest [--start 2019] [--format half_ppr] [--holdout 2024]

Every target week is predicted by models that only saw earlier weeks. 2018 is history and training
data only. Seasons from --holdout on are reported separately: model design decisions were made
looking only at the earlier (development) seasons, so the holdout is the honest test.

Writes data/processed/backtest/*.parquet (full predictions), reports/backtest_<format>.md, and the
small tables in reports/data/ that the dashboard reads (all committed).
"""
import argparse
import logging

import numpy as np
import polars as pl

from scripts._common import md_table, setup_logging
from src.config import PROCESSED, ROOT
from src.eval.backtest import make_dataset, walk_forward
from src.eval.metrics import position_week_metrics, stat_errors, summarize
from src.eval.uncertainty import residual_table
from src.features.context import ContextData
from src.features.data import player_games, regular_season_weeks
from src.models.gbm import ContextGBM
from src.models.stat_averages import all_average_models
from src.scoring import DEFAULT_FORMAT, FORMATS

log = logging.getLogger(__name__)

CHALLENGER, BASELINE = "gbm_context", "avg_ewm"
VOLUME = {"QB": "attempts", "RB": "carries", "WR": "targets", "TE": "targets"}
SEGMENTS = {
    "Teammate(s) newly out: 10%+ of targets vacated": pl.col("avail_vacated_target_share") >= 0.10,
    "Teammate(s) newly out: 10%+ of carries vacated": pl.col("avail_vacated_carry_share") >= 0.10,
    "Team's starting QB out": pl.col("avail_qb_out") == 1,
    "Big favorite (7+ points)": pl.col("game_spread") >= 7,
    "Big underdog (7+ points)": pl.col("game_spread") <= -7,
    "High total (48+)": pl.col("game_total") >= 48,
    "Low total (40 or less)": pl.col("game_total") <= 40,
    "Listed questionable": pl.col("avail_questionable") == 1,
    "Back from 2+ weeks away": pl.col("role_weeks_since_played") >= 3,
    "Volume trending up (last 5)": pl.col("trend_vol") >= 0.75,
    "Volume trending down (last 5)": pl.col("trend_vol") <= -0.75,
    "Tough matchup (bottom-8 defense vs position)": pl.col("dvp_fp_rank") >= 25,
    "Soft matchup (top-8 defense vs position)": pl.col("dvp_fp_rank") <= 8,
    "All player-games": pl.col("player_id").is_not_null(),
}


def paired(pw: pl.DataFrame, holdout: int, n_boot: int = 2000) -> pl.DataFrame:
    """Challenger minus baseline, per week (averaged over positions), with a bootstrap 95% CI over weeks.
    Negative MAE difference = challenger better."""
    rows = []
    wide = pw.filter(pl.col("model").is_in([CHALLENGER, BASELINE])).pivot(
        on="model", index=["season", "week", "fantasy_pos"], values=["mae", "spearman", "top_n_hit"])
    rng = np.random.default_rng(0)
    for period, f in {"Development (2019-%d)" % (holdout - 1): pl.col("season") < holdout,
                      "Holdout (%d+)" % holdout: pl.col("season") >= holdout, "All": pl.lit(True)}.items():
        w = wide.filter(f)
        for metric in ("mae", "spearman", "top_n_hit"):
            d = w.with_columns((pl.col(f"{metric}_{CHALLENGER}") - pl.col(f"{metric}_{BASELINE}")).alias("d"))
            wk = d.group_by("season", "week").agg(pl.col("d").mean())["d"].to_numpy()
            boots = rng.choice(wk, (n_boot, wk.size)).mean(axis=1)
            wins = int((d["d"] < 0).sum() if metric == "mae" else (d["d"] > 0).sum())
            ties = int((d["d"] == 0).sum())
            rows.append((period, metric, float(wk.mean()), float(np.percentile(boots, 2.5)),
                         float(np.percentile(boots, 97.5)), wins / max(d.height - ties, 1), ties, int(d.height)))
    return pl.DataFrame(rows, schema=["period", "metric", "diff", "ci_lo", "ci_hi", "challenger_win_rate", "ties",
                                      "position_weeks"], orient="row")


def calibration(preds: pl.DataFrame) -> pl.DataFrame:
    """Mean projected vs mean actual by projection decile, per position: points and volume."""
    out = []
    for m in (CHALLENGER, BASELINE):
        p = preds.filter(pl.col("model") == m)
        for pos, vol in VOLUME.items():
            q = p.filter(pl.col("fantasy_pos") == pos)
            for what, pc, ac in (("fantasy points", "pred", "actual"), (vol, f"pred__{vol}", f"actual__{vol}")):
                out.append(q.select(
                    pl.lit(m).alias("model"), pl.lit(pos).alias("fantasy_pos"), pl.lit(what).alias("measure"),
                    pl.col(pc).qcut(10, labels=[str(i) for i in range(1, 11)], allow_duplicates=True).alias("decile"),
                    pl.col(pc).alias("p"), pl.col(ac).alias("a"),
                ).group_by("model", "fantasy_pos", "measure", "decile").agg(
                    pl.col("p").mean().alias("projected"), pl.col("a").mean().alias("actual"), pl.len().alias("n")))
    return pl.concat(out).with_columns(pl.col("decile").cast(pl.Utf8).cast(pl.Int32)).sort("model", "fantasy_pos", "measure", "decile")


def segments(preds: pl.DataFrame, data: pl.DataFrame) -> pl.DataFrame:
    """Player-game MAE for each model inside situations the context model is meant to handle."""
    ctx = data.select("season", "week", "player_id", "avail_vacated_target_share", "avail_vacated_carry_share",
                      "avail_qb_out", "game_spread", "game_total", "avail_questionable", "role_weeks_since_played",
                      "dvp_fp_rank", "fantasy_pos", "trend_targets", "trend_carries", "trend_attempts")
    ctx = ctx.with_columns(pl.when(pl.col("fantasy_pos") == "QB").then("trend_attempts")
                           .when(pl.col("fantasy_pos") == "RB").then("trend_carries")
                           .otherwise("trend_targets").alias("trend_vol")).drop("fantasy_pos")
    p = preds.filter(pl.col("model").is_in([CHALLENGER, BASELINE])).join(ctx, on=["season", "week", "player_id"])
    rows = []
    for name, f in SEGMENTS.items():
        s = p.filter(f.fill_null(False))
        for m, g in s.group_by("model"):
            rows.append((name, m[0], g.height, float((g["pred"] - g["actual"]).abs().mean()),
                         float((g["pred"] - g["actual"]).mean())))
    return pl.DataFrame(rows, schema=["segment", "model", "player_games", "mae", "bias"], orient="row")


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=2019, help="first season to evaluate (earlier seasons are history only)")
    p.add_argument("--holdout", type=int, default=2024, help="first season of the holdout period")
    p.add_argument("--format", default=DEFAULT_FORMAT, choices=FORMATS)
    a = p.parse_args()

    pg = player_games()
    ctx = ContextData.load()
    all_weeks = [w for w in regular_season_weeks(pg, a.start - 1) if w != (a.start - 1, 1)]
    targets = [w for w in all_weeks if w[0] >= a.start]
    data = make_dataset(pg, all_weeks, a.format, ctx=ctx)
    gbm = ContextGBM()
    preds = walk_forward(data, [*all_average_models(), gbm], targets, a.format)
    pw = position_week_metrics(preds)
    se = stat_errors(preds)

    out = PROCESSED / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    preds.write_parquet(out / f"predictions_{a.format}.parquet")
    pw.write_parquet(out / f"position_week_metrics_{a.format}.parquet")

    pr = paired(pw, a.holdout)
    cal = calibration(preds)
    seg = segments(preds, data)
    imp = gbm.importance()
    resid = residual_table(preds, CHALLENGER, min_season=a.holdout - 2)
    d = ROOT / "reports" / "data"
    d.mkdir(parents=True, exist_ok=True)
    for name, df in {f"backtest_position_week_{a.format}": pw, f"backtest_stat_errors_{a.format}": se,
                     f"eval_paired_{a.format}": pr, f"eval_calibration_{a.format}": cal,
                     f"eval_segments_{a.format}": seg, "eval_importance": imp,
                     f"residuals_{a.format}": resid}.items():
        df.write_parquet(d / f"{name}.parquet")

    period = pl.when(pl.col("season") >= a.holdout).then(pl.lit(f"holdout {a.holdout}+")).otherwise(pl.lit(f"dev {a.start}-{a.holdout - 1}"))
    overall = summarize(pw).sort("mae")
    by_period = summarize(pw.with_columns(period.alias("period")), ["period"]).sort("period", "mae")
    by_pos = summarize(pw, ["fantasy_pos"]).pivot(on="model", index="fantasy_pos", values="mae")
    by_season = summarize(pw, ["season"]).pivot(on="model", index="season", values="mae").sort("season")
    stat_mae = se.pivot(on="model", index=["fantasy_pos", "stat", "actual_mean"], values="mae")
    vol = se.join(pl.DataFrame({"fantasy_pos": list(VOLUME), "stat": list(VOLUME.values())}),
                  on=["fantasy_pos", "stat"]).select("fantasy_pos", "stat", "model", "mae", "bias").sort("fantasy_pos", "mae")
    seg_w = seg.pivot(on="model", index=["segment"], values="mae").join(
        seg.filter(pl.col("model") == CHALLENGER).select("segment", "player_games"), on="segment").with_columns(
        ((pl.col(CHALLENGER) / pl.col(BASELINE) - 1) * 100).round(1).alias("change_%")).sort("change_%")
    grp = imp.group_by("stat", "group").agg(pl.col("gain_share").sum()).pivot(on="stat", index="group", values="gain_share")
    vol_imp = grp.select("group", *[c for c in ("attempts", "carries", "targets") if c in grp.columns]).sort("targets", descending=True)

    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    print("FANTASY POINTS", overall, "BY PERIOD", by_period, "PAIRED (gbm_context - avg_ewm)", pr,
          "VOLUME", vol, "SEGMENTS", seg_w, sep="\n\n")

    def r(df):
        return md_table(df.with_columns(pl.selectors.float().round(3)))

    reports = ROOT / "reports"
    (reports / f"backtest_{a.format}.md").write_text(
        f"# Walk-forward backtest ({a.format})\n\n"
        f"Target weeks: {targets[0]} to {targets[-1]} (regular season, {len(targets)} weeks). Each week is "
        f"predicted by models trained only on earlier weeks (2018 on). Universe: players who played that week and "
        f"have at least one prior game ({preds.filter(pl.col('model') == BASELINE).height:,} player-games). "
        f"Fantasy-point metrics are computed per position-week, then averaged. Points come from the projected stat "
        f"line.\n\nModel design was decided on the development seasons ({a.start}-{a.holdout - 1}); "
        f"{a.holdout} onward is the holdout.\n\n"
        f"## Fantasy points\n\n{r(overall)}\n\n## By period\n\n{r(by_period)}\n\n"
        f"## {CHALLENGER} vs {BASELINE}, week by week\n\n"
        f"`diff` is {CHALLENGER} minus {BASELINE}, averaged over weeks (negative MAE = {CHALLENGER} better), with a "
        f"bootstrap 95% CI over weeks. `challenger_win_rate` is the share of position-weeks it wins, ties excluded "
        f"(top-N hit rates often tie).\n\n{r(pr)}\n\n"
        f"## Volume (per player-game)\n\n{r(vol)}\n\n"
        f"## Situations (fantasy-point MAE per player-game)\n\n{r(seg_w)}\n\n"
        f"## What drives the volume projections ({CHALLENGER}, share of model gain)\n\n{r(vol_imp)}\n\n"
        f"## Fantasy-point MAE by position\n\n{r(by_pos)}\n\n"
        f"## Fantasy-point MAE by season\n\n{r(by_season)}\n\n"
        f"## Stat MAE by position (per player-game)\n\n{r(stat_mae)}\n"
    )


if __name__ == "__main__":
    main()
