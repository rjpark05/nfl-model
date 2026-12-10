"""How far off a projection tends to be, from the model's own walk-forward misses.

For each position and stat (and fantasy points), backtest predictions are split into bins by the
projected value. Each bin stores the 1st-99th percentiles of (actual - projected). That gives:

* a floor and ceiling for a projection (10th and 90th percentile outcome), and
* P(actual > line) for a sportsbook prop: the share of past misses big enough to clear the line.

Misses are taken from the backtest, which only ever predicts weeks after the training data, so they
are honest out-of-sample errors. The table is small and committed (reports/data/), so a fresh clone
can use it.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.eval.metrics import RELEVANT_STATS

N_BINS = 8
PCTS = np.arange(1, 100)


def residual_table(preds: pl.DataFrame, model: str, min_season: int) -> pl.DataFrame:
    """preds: walk_forward output. Rows: fantasy_pos, stat ('fp' or a stat name), bin, lo, hi, pct, resid."""
    p = preds.filter((pl.col("model") == model) & (pl.col("season") >= min_season))
    out = []
    for pos, stats in RELEVANT_STATS.items():
        q = p.filter(pl.col("fantasy_pos") == pos)
        for stat in ("fp", *stats):
            pred, act = ("pred", "actual") if stat == "fp" else (f"pred__{stat}", f"actual__{stat}")
            d = q.select(pl.col(pred).alias("p"), pl.col(act).alias("a")).drop_nulls()
            if d.height < N_BINS * 50:
                continue
            edges = np.unique(np.quantile(d["p"].to_numpy(), np.linspace(0, 1, N_BINS + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
            b = np.digitize(d["p"].to_numpy(), edges[1:-1])
            r = (d["a"] - d["p"]).to_numpy()
            for i in range(len(edges) - 1):
                ri = r[b == i]
                if ri.size < 30:
                    continue
                for pct, v in zip(PCTS, np.percentile(ri, PCTS)):
                    out.append((pos, stat, i, float(edges[i]), float(edges[i + 1]), int(pct), float(v)))
    return pl.DataFrame(out, schema=["fantasy_pos", "stat", "bin", "lo", "hi", "pct", "resid"], orient="row")


def _bin_resids(table: pl.DataFrame, pos: str, stat: str, pred: float) -> np.ndarray | None:
    t = table.filter((pl.col("fantasy_pos") == pos) & (pl.col("stat") == stat)
                     & (pl.col("lo") <= pred) & (pl.col("hi") > pred))
    return t.sort("pct")["resid"].to_numpy() if t.height else None


def interval(table: pl.DataFrame, df: pl.DataFrame, pred_col: str, stat: str = "fp",
             lo_pct: int = 10, hi_pct: int = 90) -> pl.DataFrame:
    """Adds <pred_col>_lo and <pred_col>_hi: the lo_pct / hi_pct outcomes, floored at 0."""
    t = table.filter((pl.col("stat") == stat) & pl.col("pct").is_in([lo_pct, hi_pct]))
    wide = t.pivot(on="pct", index=["fantasy_pos", "lo", "hi"], values="resid").rename(
        {str(lo_pct): "_rlo", str(hi_pct): "_rhi"})
    d = df.with_row_index("_i")
    j = d.join(wide, on="fantasy_pos", how="left").filter(
        (pl.col(pred_col) >= pl.col("lo")) & (pl.col(pred_col) < pl.col("hi")))
    j = j.select("_i", "_rlo", "_rhi")
    return d.join(j, on="_i", how="left").with_columns(
        (pl.col(pred_col) + pl.col("_rlo")).clip(0).alias(f"{pred_col}_lo"),
        (pl.col(pred_col) + pl.col("_rhi")).clip(0).alias(f"{pred_col}_hi"),
    ).drop("_i", "_rlo", "_rhi")


def prob_over(table: pl.DataFrame, pos: str, stat: str, pred: float, line: float) -> float | None:
    """P(actual > line) given a projection, from the empirical miss distribution."""
    r = _bin_resids(table, pos, stat, pred)
    if r is None or pred is None or line is None:
        return None
    # each stored percentile stands for 1% of outcomes; interpolate for a smooth answer
    return float(1 - np.interp(line - pred, r, PCTS / 100, left=0.0, right=1.0))


def quantiles(table: pl.DataFrame, pos: str, stat: str, pred: float, pcts) -> list[float] | None:
    """Outcomes at the given percentiles (1-99) for a projection of `pred`, floored at 0."""
    r = _bin_resids(table, pos, stat, pred)
    if r is None or pred is None:
        return None
    return [max(0.0, float(pred + np.interp(p, PCTS, r))) for p in pcts]
