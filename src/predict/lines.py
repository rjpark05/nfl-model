"""Model projections next to sportsbook player props.

For each prop (player, stat, book): the line, the book's no-vig probability of the over, the model's
projection of that stat, and the model's probability of the over (src.eval.uncertainty.prob_over,
from the model's own past misses). `edge` = model P(over) - book P(over).

Once the games are played, score_lines grades both against what happened: the error of the line vs
the error of the model, and how often the model's lean (over or under the line) was right.
"""
from __future__ import annotations

import re
import unicodedata

import polars as pl

from src.eval.uncertainty import prob_over

SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm_name(s: str | None) -> str | None:
    if s is None:
        return None
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = SUFFIX.sub("", re.sub(r"[.'\-]", "", s))
    return re.sub(r"\s+", " ", s).strip()


def implied(price: pl.Expr) -> pl.Expr:
    return pl.when(price > 0).then(100 / (price + 100)).otherwise(-price / (-price + 100))


def book_lines(props: pl.DataFrame) -> pl.DataFrame:
    """One row per (event, book, player, stat): line, over/under prices, no-vig P(over)."""
    p = props.filter(pl.col("stat").is_not_null() & pl.col("side").is_in(["Over", "Under"]))
    w = p.pivot(on="side", index=["event_id", "home_team", "away_team", "commence_time", "bookmaker", "book",
                                  "stat", "player_name", "point"], values="price", aggregate_function="first")
    for c in ("Over", "Under"):
        if c not in w.columns:
            w = w.with_columns(pl.lit(None, pl.Int64).alias(c))
    io, iu = implied(pl.col("over_price")), implied(pl.col("under_price"))
    return w.rename({"Over": "over_price", "Under": "under_price", "point": "line"}).with_columns(
        (io / (io + iu)).alias("book_p_over"),
        pl.col("player_name").map_elements(norm_name, return_dtype=pl.Utf8).alias("_name"))


def compare(log: pl.DataFrame, props: pl.DataFrame, resid: pl.DataFrame | None, model: str) -> pl.DataFrame:
    """Props joined to one model's projections (matched on name and team)."""
    from src.scoring import STATS
    lines = book_lines(props)
    proj = (log.filter(pl.col("model") == model)
            .select("player_id", "player_name", "fantasy_pos", "team", "opponent", "injury_status", *STATS)
            .unpivot(index=["player_id", "player_name", "fantasy_pos", "team", "opponent", "injury_status"],
                     variable_name="stat", value_name="model_proj")
            .with_columns(pl.col("player_name").map_elements(norm_name, return_dtype=pl.Utf8).alias("_name")))
    j = (lines.join(proj, on=["_name", "stat"], how="inner", suffix="_log")
         .filter((pl.col("team") == pl.col("home_team")) | (pl.col("team") == pl.col("away_team"))))
    if resid is not None and j.height:
        j = j.with_columns(pl.struct("fantasy_pos", "stat", "model_proj", "line").map_elements(
            lambda r: prob_over(resid, r["fantasy_pos"], r["stat"], r["model_proj"], r["line"]),
            return_dtype=pl.Float64).alias("model_p_over"))
    else:
        j = j.with_columns(pl.lit(None, pl.Float64).alias("model_p_over"))
    return j.with_columns(
        (pl.col("model_proj") - pl.col("line")).alias("diff"),
        (pl.col("model_p_over") - pl.col("book_p_over")).alias("edge"),
    ).select("player_id", pl.col("player_name_log").alias("player_name"), "fantasy_pos", "team", "opponent",
             "injury_status", "stat", "book", "line", "over_price", "under_price", "book_p_over", "model_proj",
             "diff", "model_p_over", "edge", "commence_time")


def score_lines(cmp: pl.DataFrame, actual: pl.DataFrame) -> pl.DataFrame:
    """cmp: compare() output; actual: player_id + one column per stat. Adds actual, errors and whether
    the model's lean was right (pushes, actual == line, are left out of lean_correct)."""
    a = actual.unpivot(index="player_id", variable_name="stat", value_name="actual")
    j = cmp.join(a, on=["player_id", "stat"], how="inner")
    return j.with_columns(
        (pl.col("actual") - pl.col("line")).abs().alias("line_abs_err"),
        (pl.col("actual") - pl.col("model_proj")).abs().alias("model_abs_err"),
        pl.when(pl.col("actual") == pl.col("line")).then(None)
        .otherwise((pl.col("diff") > 0) == (pl.col("actual") > pl.col("line"))).alias("lean_correct"),
    )


# ---------------------------------------------------------------- one pick per prop, with a tier
# How a pick is valued (see picks()):
#   market chance  the other books' average no-vig chance at the same line (the consensus)
#   model chance   the context model's chance, after taking out its slate-wide lean
#   our chance     market + K x (model - market). K is how much of the model's disagreement to believe,
#                  learned from settled bets (src.eval.market.learned_k): every loss feeds back into it.
#                  On 2026 week 14's first 345 settled bets the best K was 0.25; trusting the model
#                  fully (K = 1) did worse than the market alone.
#   ev             profit per $100 at the book's actual price if "our chance" is right (vig included)
# A book whose price beats the consensus shows positive EV even when the model agrees with the market:
# that's line shopping, the most reliable edge there is.
K_PRIOR = 0.25
STRONG_EV, LEAN_EV = 4.0, 1.5   # $ per $100 at our chance; judgment calls, checked by the ledger
NEWS_P = 0.80        # model this sure against a book line usually means news it hasn't seen
NEWS_GAP = 0.20      # nor does a model-market gap this wide: on week 14 these went 16-25 (-$1,000)
TIER_ORDER = ["Strong", "Lean", "Check news", "Pass"]
# Role check: when the book's line and the model's projection are this far apart on a volume or
# yardage stat, they disagree about the player's role (new starter, demotion, injury), not about a
# normal game. Every prop of that player is flagged, since the same news drives all of them.
# stat -> (min line to apply, low ratio, high ratio) for model projection / line
ROLE_GAP = {"attempts": (10, 0.7, 1.43), "carries": (5, 0.7, 1.43), "receptions": (2.5, 0.6, 1.67),
            "passing_yards": (50, 0.6, 1.67), "rushing_yards": (5, 0.5, 2.0), "receiving_yards": (5, 0.5, 2.0)}


def role_gap() -> pl.Expr:
    """True where projection / line falls outside the ROLE_GAP band for that stat."""
    expr = pl.lit(False)
    for stat, (min_line, lo, hi) in ROLE_GAP.items():
        r = pl.col("model_proj") / pl.col("line")
        expr = expr | ((pl.col("stat") == stat) & (pl.col("line") >= min_line) & ((r < lo) | (r > hi)))
    return expr


def payout(price: pl.Expr) -> pl.Expr:
    """Profit per 1 staked at American odds."""
    return pl.when(price > 0).then(price / 100).otherwise(100 / -price)


def picks(cmp: pl.DataFrame, k: float = K_PRIOR) -> pl.DataFrame:
    """One row per (player, stat): the side the model favors and the best price for it.

    lean_adj  the model's median (model P(over) - book P(over)) for that stat across the slate. The
              model leans under on most stats against the books; a lean that uniform is an offset,
              not hundreds of separate edges, so it's taken out first.
    side      Over / Under: where the adjusted model chance beats the books' average no-vig chance
    model_p   adjusted model chance of that side;  book_p: the chosen book's own no-vig chance of it
    market_p  consensus no-vig chance of that side at the chosen line: the other books quoting the
              same line (the book's own when nobody else does)
    p         our chance: market_p + k x (model_p - market_p)
    edge      model_p - market_p: how far the model disagrees with the market
    price_edge market_p - the price's break-even chance: how much the price beats the consensus
    ev        expected profit per $100 at the price if p is right (vig included)
    news      the player has a role gap on any prop, model_p >= NEWS_P, or edge >= NEWS_GAP
    tier      Check news (news), Strong (ev >= STRONG_EV), Lean (ev >= LEAN_EV), Pass
    """
    cols = ("side", "model_p", "book_p", "market_p", "p", "k", "price", "edge", "price_edge", "ev", "tier",
            "n_books", "other_books")
    if cmp.is_empty():
        return cmp.with_columns(*(pl.lit(None).alias(c) for c in cols))
    key = ["player_id", "stat"]
    at_line = ["player_id", "stat", "line"]
    d = cmp.filter(pl.col("model_p_over").is_not_null() & pl.col("book_p_over").is_not_null()).with_columns(
        pl.col("book_p_over").mean().over(key).alias("_cons"),
        (pl.col("model_p_over") - pl.col("book_p_over")).median().over("stat").alias("lean_adj"),
        pl.col("book_p_over").sum().over(at_line).alias("_sum"), pl.len().over(at_line).alias("_n"))
    d = d.with_columns(
        (pl.col("model_p_over") - pl.col("lean_adj")).clip(0.01, 0.99).alias("model_p_over_adj"),
        # leave this book out of its own consensus, so an outlier price stands out
        pl.when(pl.col("_n") > 1).then((pl.col("_sum") - pl.col("book_p_over")) / (pl.col("_n") - 1))
        .otherwise(pl.col("book_p_over")).alias("market_p_over"))
    d = d.with_columns(pl.when(pl.col("model_p_over_adj") >= pl.col("_cons")).then(pl.lit("Over"))
                       .otherwise(pl.lit("Under")).alias("side"))
    over = pl.col("side") == "Over"

    def side(c):
        return pl.when(over).then(pl.col(c)).otherwise(1 - pl.col(c))

    d = d.with_columns(
        side("model_p_over_adj").alias("model_p"), side("book_p_over").alias("book_p"),
        side("market_p_over").alias("market_p"),
        pl.when(over).then(pl.col("over_price")).otherwise(pl.col("under_price")).alias("price"),
    ).filter(pl.col("price").is_not_null())
    d = d.with_columns(
        pl.lit(float(k)).alias("k"),
        (pl.col("market_p") + k * (pl.col("model_p") - pl.col("market_p"))).alias("p"),
        (pl.col("model_p") - pl.col("market_p")).alias("edge"),
        (pl.col("market_p") - implied(pl.col("price"))).alias("price_edge"),
    ).with_columns(
        (100 * (pl.col("p") * payout(pl.col("price")) - (1 - pl.col("p")))).alias("ev"),
        (pl.col("book") + " " + pl.col("line").cast(pl.Utf8) + " ("
         + pl.when(pl.col("price") > 0).then(pl.lit("+")).otherwise(pl.lit(""))
         + pl.col("price").cast(pl.Utf8) + ")").alias("_desc"))
    best = d.sort(["ev", "book"], descending=[True, False]).group_by(key, maintain_order=True).agg(
        pl.all().first(), pl.col("_desc").slice(1).str.join(", ").alias("other_books"), pl.len().alias("n_books"))
    best = best.with_columns(role_gap().alias("role_gap")).with_columns(
        (pl.col("role_gap").any().over("player_id") | (pl.col("model_p") >= NEWS_P)
         | (pl.col("edge") >= NEWS_GAP)).alias("news"))
    tier = (pl.when(pl.col("news")).then(pl.lit("Check news"))
            .when(pl.col("ev") >= STRONG_EV).then(pl.lit("Strong"))
            .when(pl.col("ev") >= LEAN_EV).then(pl.lit("Lean"))
            .otherwise(pl.lit("Pass")))
    return (best.with_columns(tier.alias("tier"))
            .with_columns(pl.col("tier").replace_strict({t: i for i, t in enumerate(TIER_ORDER)}).alias("_t"))
            .sort(["_t", "ev"], descending=[False, True]).drop("_t", "_cons", "_desc", "_sum", "_n"))


def score_picks(pk: pl.DataFrame, actual: pl.DataFrame) -> pl.DataFrame:
    """pk: picks() output; actual: player_id + one column per stat. Adds actual, won (None on a push)
    and profit for a $100 stake at the pick's price (0 on a push)."""
    a = actual.unpivot(index="player_id", variable_name="stat", value_name="actual")
    j = pk.join(a, on=["player_id", "stat"], how="inner")
    won = (pl.when(pl.col("actual") == pl.col("line")).then(None)
           .when(pl.col("side") == "Over").then(pl.col("actual") > pl.col("line"))
           .otherwise(pl.col("actual") < pl.col("line")))
    return j.with_columns(won.alias("won")).with_columns(
        pl.when(pl.col("won").is_null()).then(0.0)
        .when(pl.col("won")).then(100 * payout(pl.col("price"))).otherwise(-100.0).alias("profit"))
