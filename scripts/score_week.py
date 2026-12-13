"""Score a logged week once its games are in the database.

    python -m scripts.score_week [--season 2026 --week 13] [--no-update]

Writes predictions/scored/<season>_wk<WW>.parquet and refreshes reports/live_scores.md, which
summarizes every scored week so far, including how the context model's rankings compare with the
FantasyPros expert consensus. If sportsbook props were archived for the week (make lines), it also
grades the lines against the model (data/processed/lines_scored/) and adds the week's picks to the
permanent pick ledger (src/predict/ledger.py). reports/live_props.md lists every Strong pick as a $100
single bet at the best price, with weekly and lifetime EV against actual profit. Run it as often as
you like during the week: picks lock at kickoff and later games show as pending until played.
--rerecord-picks rebuilds the week's picks from scratch.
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
    p.add_argument("--rerecord-picks", action="store_true",
                   help="rebuild this week's picks from scratch (picks otherwise lock at kickoff)")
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
    score_props(season, week, r["rows"], rerecord=a.rerecord_picks)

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


def score_props(season: int, week: int, rows: pl.DataFrame, rerecord: bool = False) -> None:
    """Grade archived sportsbook props, add the week's picks to the ledger and write the Strong report."""
    from src.ingest.odds import load_props
    from src.predict import ledger
    from src.predict.lines import compare, picks, score_lines
    from src.predict.weekly import code_version, log_path
    from src.config import PROCESSED
    from src.scoring import STATS
    props = load_props(season, week)
    if props is None:
        return
    resid_p = ROOT / "reports" / "data" / "residuals_half_ppr.parquet"
    resid = pl.read_parquet(resid_p) if resid_p.exists() else None
    played = rows.filter(~pl.col("did_not_play") & (pl.col("model") == "gbm_context"))
    actual = played.select("player_id", *[pl.col(f"actual__{s}").alias(s) for s in STATS])
    final_teams = set(rows["team"].drop_nulls()) | set(rows["opponent"].drop_nulls())

    # line accuracy for the games played so far (data/processed/lines_scored/)
    graded = score_lines(compare(rows.filter(pl.col("model") == "gbm_context"), props, resid, "gbm_context"), actual)
    d = PROCESSED / "lines_scored"
    d.mkdir(parents=True, exist_ok=True)
    graded.write_parquet(d / f"{season}_wk{week:02d}.parquet")

    # the dashboard's picks for the whole slate (same projections, lines and tiers), into the ledger
    cmp = compare(pl.read_parquet(log_path(season, week)), props, resid, "gbm_context")
    from src.eval.market import line_history
    from src.ingest.odds import load_pulls
    hist = line_history(load_pulls(season, week))
    # K (how much of the model's disagreement with the market to believe) is re-learned from every bet
    # settled so far, so each week's losses shape the next picks; picks already locked keep their own K
    from src.eval.market import learned_k
    kinfo = learned_k(ledger.load())
    print(f"K = {kinfo['k']:.3f} (from {kinfo['bets']} settled bets; best fit {kinfo['k_fit']}, prior {kinfo['prior']})")
    led = ledger.record_week(picks(cmp, kinfo["k"]), actual, final_teams, season, week, code_version(),
                             force=rerecord, history=hist)
    run = ledger.running(led, "Strong")
    (ROOT / "reports" / "live_props.md").write_text(strong_report(led, run))
    (ROOT / "reports" / "model_check.md").write_text(model_check_report(led))

    print("props graded:", graded.height)
    wk = run.filter((pl.col("season") == season) & (pl.col("week") == week))
    if wk.height:
        w = wk.row(0, named=True)
        pend = f", {w['pending']} pending" if w["pending"] else ""
        print(f"Strong picks {season} wk{week}: {w['picks']} bets, {w['wins']}-{w['losses']}-{w['pushes']}{pend}"
              f" · weekly EV {money(w['ev'])} · profit so far {money(w['profit'])}")
    if run.height:
        t = run.row(-1, named=True)
        print(f"Strong picks lifetime: {t['cum_wins']}-{t['cum_losses']}-{t['cum_pushes']} · lifetime EV "
              f"{money(t['cum_ev'])} · profit {money(t['cum_profit'])} on ${t['cum_staked']:,.0f} staked"
              + (f" (ROI {t['cum_roi']:+.1%})" if t["cum_roi"] is not None else ""))
    else:
        print(f"No Strong picks in {season} wk{week}.")


def money(v: float | None) -> str:
    return "—" if v is None else f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"


def american(price: float) -> str:
    return f"{price:+.0f}"


STAT_SHORT = {"attempts": "pass att", "completions": "completions", "passing_yards": "pass yds",
              "passing_tds": "pass TDs", "interceptions": "INTs", "carries": "carries", "rushing_yards": "rush yds",
              "rushing_tds": "rush TDs", "receptions": "receptions", "receiving_yards": "rec yds",
              "receiving_tds": "rec TDs"}
OUTCOME = {"won": "Won", "lost": "Lost", "push": "Push", "pending": "Pending", "void": "Void (DNP)"}


def strong_report(led: pl.DataFrame, run: pl.DataFrame) -> str:
    """reports/live_props.md: every Strong pick as a single $100 bet at the best price, with weekly and
    lifetime EV against actual profit."""
    out = ["# Strong picks: $100 single bets at the best line\n",
           "Every Strong pick from the Sportsbook tab, bet as a single $100 wager at the best price between "
           "DraftKings and FanDuel. **To win** is the profit if it hits. **EV** is what the model expected the bet "
           "to make (its chance of winning x to win, minus its chance of losing x $100). **Weekly EV** adds up a "
           "week's bets and **lifetime EV** is the running total; profit is what they actually made. If profit "
           "keeps falling well short of EV, the model's chances are too confident. Pushes return the stake; a "
           "player who didn't play voids the bet. About 52.4% wins breaks even at -110.\n"]
    if run.is_empty():
        out.append("No Strong picks recorded yet.\n")
        return "\n".join(out)
    t = run.row(-1, named=True)
    roi = f" (ROI {t['cum_roi']:+.1%})" if t["cum_roi"] is not None else ""
    pend = f", {t['cum_pending']} pending" if t["cum_pending"] else ""
    out.append(f"## Lifetime\n\n**{t['cum_wins']}-{t['cum_losses']}-{t['cum_pushes']}** (W-L-push{pend}) · "
               f"lifetime EV **{money(t['cum_ev'])}** · profit **{money(t['cum_profit'])}** on "
               f"${t['cum_staked']:,.0f} settled{roi}. EV of the settled bets alone: {money(t['cum_ev_settled'])}.\n")
    weeks = run.select(
        pl.format("{} wk{}", "season", "week").alias("week"), pl.col("picks").alias("bets"),
        pl.format("{}-{}-{}", "wins", "losses", "pushes").alias("W-L-P"), "pending",
        pl.col("ev").map_elements(money, return_dtype=pl.Utf8).alias("weekly EV"),
        pl.col("profit").map_elements(money, return_dtype=pl.Utf8).alias("weekly profit"),
        pl.col("cum_ev").map_elements(money, return_dtype=pl.Utf8).alias("lifetime EV"),
        pl.col("cum_profit").map_elements(money, return_dtype=pl.Utf8).alias("lifetime profit"))
    out.append(f"## By week\n\n{md_table(weeks.reverse())}\n")
    sp = ledger_strong(led)
    for (s, w), g in sp.group_by(["season", "week"], maintain_order=True):
        tbl = g.select(
            pl.col("player_name").alias("player"), pl.col("team"),
            pl.format("{} {} {}", "side", pl.col("line").round(1),
                      pl.col("stat").replace_strict(STAT_SHORT, default=pl.col("stat"))).alias("bet"),
            pl.format("{} {}", "book", pl.col("price").map_elements(american, return_dtype=pl.Utf8)).alias("best price"),
            pl.col("to_win").map_elements(money, return_dtype=pl.Utf8).alias("to win"),
            pl.col("ev").map_elements(money, return_dtype=pl.Utf8).alias("EV"),
            pl.col("actual").round(1).alias("result"),
            pl.col("status").replace_strict(OUTCOME, default=pl.col("status")).alias("outcome"),
            pl.col("profit").map_elements(money, return_dtype=pl.Utf8).alias("profit"))
        out.append(f"## {s} week {w}\n\n{md_table(tbl)}\n")
    return "\n".join(out)


def pct(v: float | None, signed: bool = False) -> str:
    return "—" if v is None else (f"{v:+.1%}" if signed else f"{v:.1%}")


def model_check_report(led: pl.DataFrame) -> str:
    """reports/model_check.md: calibration and closing line value over every recorded pick."""
    from src.eval import market
    out = ["# Model check: calibration and closing line value\n",
           "Report only: nothing here changes the picks. Uses every settled bet in every tier (one pick per player "
           "and stat), since Strong alone takes most of a season to say anything. Bets in the same game move "
           "together, so the real uncertainty is somewhat wider than the ± shown.\n"]
    cal = market.calibration(led)
    b = market.brier(led)
    out.append("## Calibration\n")
    if cal.is_empty():
        out.append("No settled bets yet.\n")
    else:
        out.append("Of the bets the model gave a given chance, how many won? A well-calibrated model's `won` matches "
                   "`model says`. `book says` is the books' no-vig chance on the same bets: if the books' column "
                   "is closer to `won`, the market knew better.\n")
        out.append(md_table(cal.select(
            pl.col("bin").alias("model chance"), "bets",
            pl.col("model_says").map_elements(pct, return_dtype=pl.Utf8).alias("model says"),
            pl.col("book_says").map_elements(pct, return_dtype=pl.Utf8).alias("book says"),
            pl.format("{} ± {}", pl.col("won").map_elements(pct, return_dtype=pl.Utf8),
                      pl.col("won_se").map_elements(pct, return_dtype=pl.Utf8)).alias("won"))) + "\n")
        out.append(f"Over {b['bets']} settled bets: log loss model {b['loss_model']:.4f} vs books "
                   f"{b['loss_book']:.4f}; Brier model {b['model']:.4f} vs books {b['book']:.4f} (lower is better). "
                   f"Telling a 3-point win-rate edge from luck takes roughly {market.needed_bets():,} bets.\n")
        fit = market.fit_blend(led)
        if fit is None:
            out.append(f"The model-vs-book weighting is fitted once there are {market.MIN_FIT} settled bets "
                       f"({b['bets']} so far).\n")
        else:
            share = f"{fit['model_share']:.0%}" if fit["model_share"] is not None else "unclear (a negative weight)"
            out.append(f"**Model vs book weighting** ({fit['bets']} bets, fitted on the same bets, so optimistic): "
                       f"won ~ {fit['intercept']:+.2f} + {fit['model_coef']:.2f} x logit(model) + "
                       f"{fit['book_coef']:.2f} x logit(book). The model's share of the weight: {share}. Log loss "
                       f"books {fit['loss_book']:.4f}, model {fit['loss_model']:.4f}, blend {fit['loss_blend']:.4f}. "
                       "A model share well below 50% means its chances should be pulled toward the market's.\n")
        by = market.calibration_by(led, ["stat", "side"]).filter(pl.col("bets") >= 5)
        if by.height:
            out.append("### By stat and side\n\nWhere the model's chances run hot (won below model says) or cold. "
                       "Groups with fewer than 5 bets left out.\n")
            out.append(md_table(by.select(
                "stat", "side", "bets", pl.col("model_says").map_elements(pct, return_dtype=pl.Utf8).alias("model says"),
                pl.col("book_says").map_elements(pct, return_dtype=pl.Utf8).alias("book says"),
                pl.col("won").map_elements(pct, return_dtype=pl.Utf8).alias("won"),
                pl.col("won_minus_model").map_elements(lambda v: pct(v, True), return_dtype=pl.Utf8)
                .alias("won - model"))) + "\n")
    out.append("## Closing line value\n")
    allc = market.clv_summary(led)
    if allc.is_empty():
        out.append("Needs two `make lines` pulls in a week (say one midweek, one a few hours before kickoff): it "
                   "compares each pick's first line with its last before kickoff. Nothing to compare yet.\n")
    else:
        out.append("Between a prop's first pull and its last before kickoff, did the market move toward the pick's "
                   "side? `beat close` counts only props that moved; above 50% over many weeks is strong evidence "
                   "of a real edge. `line move` is in points toward the pick; `chance move` is the side's no-vig "
                   "chance when the line stayed put.\n")
        tiers = market.clv_summary(led, ["tier"])
        rows = pl.concat([allc.with_columns(pl.lit("All").alias("tier")), tiers], how="diagonal_relaxed")
        out.append(md_table(rows.select(
            "tier", "tracked", "moved", "toward_pick",
            pl.col("beat_close_rate").map_elements(pct, return_dtype=pl.Utf8).alias("beat close"),
            pl.col("avg_line_move").round(2).alias("line move"),
            pl.col("avg_prob_move").map_elements(lambda v: pct(v, True), return_dtype=pl.Utf8).alias("chance move"))) + "\n")
    return "\n".join(out)


def ledger_strong(led: pl.DataFrame) -> pl.DataFrame:
    from src.predict.ledger import strong_picks
    return strong_picks(led)


if __name__ == "__main__":
    main()
