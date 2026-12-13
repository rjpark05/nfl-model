"""Is the model learning anything the market doesn't know? Two checks on the pick ledger.

Calibration: of the bets the model gave a 60% chance, did about 60% win? Measured on every settled bet
(all tiers, so there's enough data), next to the books' own no-vig chances on the same bets. With
enough bets, a small logistic fit (won ~ logit(model chance) + logit(book chance)) shows how much
weight the model's opinion deserves next to the market's. Report only: nothing here changes picks.

Closing line value (CLV): between the first pull of a prop and the last pull before kickoff, did the
market move toward the pick's side? Lines that keep moving your way are evidence of a real edge long
before wins and losses can show it. Needs at least two make lines pulls for the week (one early, one
close to kickoff); props seen in a single pull have no CLV.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from src.predict.lines import book_lines, norm_name

SETTLED = ["won", "lost"]
MIN_FIT = 300           # settled bets before the model-vs-book fit is shown
PROB_MOVE = 0.005       # smaller no-vig moves at the same line count as no move
BINS = [0.0, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0]


# --- closing line value ----------------------------------------------------------------------------
def line_history(pulls: pl.DataFrame) -> pl.DataFrame:
    """Raw props from every pull of a week -> per (player, stat, book): the first and the last line
    and no-vig P(over) seen before kickoff, and how many pulls saw it."""
    pulls = pulls.filter(pl.col("fetched_at") < pl.col("commence_time"))
    if pulls.is_empty():
        return pl.DataFrame()
    snaps = pl.concat([book_lines(g).with_columns(pl.lit(t[0]).alias("fetched_at"))
                       for t, g in pulls.group_by(["fetched_at"])], how="diagonal_relaxed")
    return (snaps.sort("fetched_at").group_by(["_name", "stat", "book"]).agg(
        pl.col("line").first().alias("open_line"), pl.col("book_p_over").first().alias("open_p_over"),
        pl.col("line").last().alias("close_line"), pl.col("book_p_over").last().alias("close_p_over"),
        pl.col("fetched_at").n_unique().alias("pulls")))


def with_clv(picks: pl.DataFrame, hist: pl.DataFrame) -> pl.DataFrame:
    """Add open/close line and side chance at the pick's book, and whether it beat the close:
    clv_line is the line move in the pick's favor (points), clv_p the move in the side's no-vig
    chance when the line didn't move. beat_close is None when there was no second pull or no move."""
    cols = ["open_line", "close_line", "open_p", "close_p", "clv_line", "clv_p", "beat_close", "pulls"]
    picks = picks.drop([c for c in cols if c in picks.columns])
    if hist.is_empty():
        return picks.with_columns(*(pl.lit(None).alias(c) for c in cols))
    j = picks.with_columns(pl.col("player_name").map_elements(norm_name, return_dtype=pl.Utf8).alias("_name")).join(
        hist, on=["_name", "stat", "book"], how="left").drop("_name")
    over = pl.col("side") == "Over"
    j = j.with_columns(
        pl.when(over).then(pl.col("open_p_over")).otherwise(1 - pl.col("open_p_over")).alias("open_p"),
        pl.when(over).then(pl.col("close_p_over")).otherwise(1 - pl.col("close_p_over")).alias("close_p"),
        pl.when(over).then(pl.col("close_line") - pl.col("open_line"))
        .otherwise(pl.col("open_line") - pl.col("close_line")).alias("clv_line"),
    ).with_columns(
        pl.when(pl.col("clv_line") == 0).then(pl.col("close_p") - pl.col("open_p")).alias("clv_p"),
    ).with_columns(
        pl.when(pl.col("pulls").fill_null(0) < 2).then(None)
        .when(pl.col("clv_line") > 0).then(True).when(pl.col("clv_line") < 0).then(False)
        .when(pl.col("clv_p") > PROB_MOVE).then(True).when(pl.col("clv_p") < -PROB_MOVE).then(False)
        .otherwise(None).alias("beat_close"))
    return j.drop("open_p_over", "close_p_over")


def clv_summary(led: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    """How often the market moved toward the picks, among picks seen in two or more pulls."""
    if "pulls" not in led.columns:
        return pl.DataFrame()
    d = led.filter(pl.col("pulls").fill_null(0) >= 2)
    if d.is_empty():
        return pl.DataFrame()
    aggs = [pl.len().alias("tracked"), pl.col("beat_close").is_not_null().sum().alias("moved"),
            pl.col("beat_close").eq(True).sum().alias("toward_pick"),
            pl.col("clv_line").mean().alias("avg_line_move"), pl.col("clv_p").mean().alias("avg_prob_move")]
    g = d.group_by(by).agg(aggs) if by else d.select(aggs)
    return g.with_columns(pl.when(pl.col("moved") > 0).then(pl.col("toward_pick") / pl.col("moved"))
                          .alias("beat_close_rate"))


# --- calibration -----------------------------------------------------------------------------------
def settled(led: pl.DataFrame) -> pl.DataFrame:
    return led.filter(pl.col("status").is_in(SETTLED) & pl.col("model_p").is_not_null() & pl.col("book_p").is_not_null()
                      ).with_columns((pl.col("status") == "won").cast(pl.Float64).alias("y"))


def calibration(led: pl.DataFrame, by: str = "model_p") -> pl.DataFrame:
    """Settled bets binned by one source's chance (model_p, or book_p for the books' own calibration):
    what the model said, what the book said, what happened."""
    d = settled(led)
    if d.is_empty():
        return pl.DataFrame()
    labels = [f"{lo:.0%}–{hi:.0%}" for lo, hi in zip(BINS[:-1], BINS[1:])]
    b = pl.lit(labels[-1])
    for edge, lab in reversed(list(zip(BINS[1:-1], labels[:-1]))):
        b = pl.when(pl.col(by) < edge).then(pl.lit(lab)).otherwise(b)
    return (d.with_columns(b.alias("bin"))
            .group_by("bin").agg(pl.len().alias("bets"), pl.col("model_p").mean().alias("model_says"),
                                 pl.col("book_p").mean().alias("book_says"), pl.col("y").mean().alias("won"),
                                 pl.col(by).min().alias("_lo"))
            .sort("_lo").drop("_lo")
            .with_columns((pl.col("won") * (1 - pl.col("won")) / pl.col("bets")).sqrt().alias("won_se")))


def calibration_by(led: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Same as calibration, grouped (e.g. by stat or side): where the model's chances run hot or cold."""
    d = settled(led)
    if d.is_empty():
        return pl.DataFrame()
    return d.group_by(by).agg(pl.len().alias("bets"), pl.col("model_p").mean().alias("model_says"),
                              pl.col("book_p").mean().alias("book_says"), pl.col("y").mean().alias("won"),
                              ).with_columns((pl.col("won") - pl.col("model_says")).alias("won_minus_model")
                                             ).sort("bets", descending=True)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_blend(led: pl.DataFrame, min_bets: int = MIN_FIT) -> dict | None:
    """Logistic fit of won on logit(model chance) and logit(book chance), by Newton's method with a
    small ridge. Returns the coefficients, the model's share of the weight and log losses (in-sample)
    for the book, the model and the blend; None below min_bets settled bets."""
    d = settled(led)
    if d.height < min_bets:
        return None
    y = d["y"].to_numpy()
    X = np.column_stack([np.ones(d.height), _logit(d["model_p"].to_numpy()), _logit(d["book_p"].to_numpy())])
    w = np.zeros(3)
    ridge = np.diag([0.0, 1.0, 1.0]) * 1e-3 * d.height
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + ridge @ w
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ w))
    bm, bb = float(w[1]), float(w[2])
    share = bm / (bm + bb) if bm + bb > 0 and bm >= 0 and bb >= 0 else None
    return {"bets": d.height, "intercept": float(w[0]), "model_coef": bm, "book_coef": bb, "model_share": share,
            "loss_book": log_loss(d["book_p"].to_numpy(), y), "loss_model": log_loss(d["model_p"].to_numpy(), y),
            "loss_blend": log_loss(p, y)}


def brier(led: pl.DataFrame) -> dict | None:
    d = settled(led)
    if d.is_empty():
        return None
    y = d["y"].to_numpy()
    return {"bets": d.height, "model": float(np.mean((d["model_p"].to_numpy() - y) ** 2)),
            "book": float(np.mean((d["book_p"].to_numpy() - y) ** 2)),
            "loss_model": log_loss(d["model_p"].to_numpy(), y), "loss_book": log_loss(d["book_p"].to_numpy(), y)}


def needed_bets(edge: float = 0.03, sd: float = 0.5) -> int:
    """Rough settled bets needed to tell a win-rate edge of `edge` from zero at about 2 standard errors."""
    return math.ceil((2 * sd / edge) ** 2)


# --- learning from settled bets --------------------------------------------------------------------
K_PRIOR_BETS = 300   # the prior counts as this many bets: early weeks can't swing K far


def learned_k(led: pl.DataFrame | None, prior: float | None = None) -> dict:
    """How much of the model's disagreement with the market to believe, learned from settled bets.

    Our chance = market + K x (model - market). For K from 0 (market only) to 1 (model only), the
    in-sample log loss over every settled bet; the best K is then pulled toward the prior with
    K_PRIOR_BETS pseudo-bets, so one odd week can't swing it. Each settled bet, win or loss, moves it:
    losses where the model disagreed most pull K down. Uses each bet's market chance (consensus) where
    recorded, else its book's own no-vig chance."""
    from src.predict.lines import K_PRIOR
    prior = K_PRIOR if prior is None else prior
    d = settled(led) if led is not None else pl.DataFrame()
    if d.is_empty():
        return {"k": prior, "k_fit": None, "bets": 0, "prior": prior}
    ref = (pl.coalesce("market_p", "book_p") if "market_p" in d.columns else pl.col("book_p"))
    d = d.with_columns(ref.alias("_ref"))
    y, m, b = d["y"].to_numpy(), d["model_p"].to_numpy(), d["_ref"].to_numpy()
    grid = np.linspace(0, 1, 101)
    losses = [log_loss(b + g * (m - b), y) for g in grid]
    k_fit = float(grid[int(np.argmin(losses))])
    n = d.height
    k = (n * k_fit + K_PRIOR_BETS * prior) / (n + K_PRIOR_BETS)
    return {"k": round(k, 3), "k_fit": k_fit, "bets": n, "prior": prior,
            "loss_market": losses[0], "loss_model": losses[-1], "loss_best": float(min(losses))}
