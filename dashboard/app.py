"""Interactive dashboard: weekly fantasy rankings, individual player outlooks, sportsbook lines, and
how well the models have done.

    streamlit run dashboard/app.py      (or: make dashboard)

Reads committed files (predictions/, reports/data/), so it works from a fresh clone. Two parts need
local data that isn't committed: sportsbook props (make lines, asks for an Odds API key) and the full
backtest predictions behind Player history (make backfill, then make backtest).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import polars as pl  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import PRIMARY_MODEL  # noqa: E402
from src.eval.metrics import RELEVANT_STATS, position_week_metrics, summarize  # noqa: E402
from src.scoring import FORMATS  # noqa: E402

PREDICTIONS = ROOT / "predictions"
CONTEXT = PREDICTIONS / "context"
REPORT_DATA = ROOT / "reports" / "data"
BACKTEST_PREDS = ROOT / "data" / "processed" / "backtest" / "predictions_half_ppr.parquet"
CHALLENGER, BASELINE = "gbm_context", "avg_ewm"

POSITIONS = ["QB", "RB", "WR", "TE"]
POS_CHOICES = POSITIONS + ["FLEX"]
FORMAT_LABELS = {"half_ppr": "Half-PPR", "ppr": "PPR", "std": "Standard"}
METRIC_LABELS = {"mae": "MAE (fantasy pts, lower is better)", "spearman": "Spearman rank corr (higher is better)",
                 "top_n_hit": "Top-N hit rate (higher is better)"}
METRIC_SHORT = {"mae": "MAE", "spearman": "Spearman rank correlation", "top_n_hit": "Top-N hit rate"}
VOLUME = {"QB": ("attempts", "Pass att"), "RB": ("carries", "Carries"), "WR": ("targets", "Targets"),
          "TE": ("targets", "Targets")}
STAT_LABELS = {"attempts": "Pass attempts", "completions": "Completions", "passing_yards": "Passing yards",
               "passing_tds": "Passing TDs", "passing_interceptions": "Interceptions", "carries": "Carries",
               "rushing_yards": "Rushing yards", "rushing_tds": "Rushing TDs", "targets": "Targets",
               "receptions": "Receptions", "receiving_yards": "Receiving yards", "receiving_tds": "Receiving TDs"}
WHY_GROUPS = ["Recent form", "Role & usage", "Last-5 trend", "Efficiency", "Team offense", "Opponent defense",
              "Vegas lines", "Venue & rest", "Availability"]

# Fixed categorical order: a model (or position) keeps its color everywhere, whatever is filtered.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_ORDER = [CHALLENGER, BASELINE, "avg_shrunk", "avg_season", "avg_last5", "avg_last3", "fantasypros_ecr"]
POS_COLORS = {"QB": SERIES[0], "RB": SERIES[1], "WR": SERIES[2], "TE": SERIES[3]}
UP, DOWN, NEUTRAL = "#257de0", "#ec4647", "#9c9c9c"


def model_colors(models) -> dict[str, str]:
    known = MODEL_ORDER + sorted(set(models) - set(MODEL_ORDER))
    return {m: SERIES[i % len(SERIES)] for i, m in enumerate(known)}


def style(fig, height: int = 380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="",
                      hovermode="closest")
    fig.update_traces(selector=dict(type="scatter"), line_width=2, marker_size=8)
    fig.update_xaxes(showgrid=False)
    return fig


def week_label(stem: str) -> str:
    s, w = stem.split("_wk")
    return f"{s} · week {int(w)}"


# ---------------------------------------------------------------- data loading
@st.cache_data
def week_logs() -> list[str]:
    return sorted((p.stem for p in PREDICTIONS.glob("*_wk*.parquet")), reverse=True)


@st.cache_data
def load_week(stem: str) -> pl.DataFrame:
    return pl.read_parquet(PREDICTIONS / f"{stem}.parquet")


@st.cache_data
def load_context(stem: str, kind: str) -> pl.DataFrame | None:
    p = CONTEXT / f"{stem}_{kind}.parquet"
    return pl.read_parquet(p) if p.exists() else None


@st.cache_data
def load_report(name: str) -> pl.DataFrame | None:
    p = REPORT_DATA / f"{name}.parquet"
    return pl.read_parquet(p) if p.exists() else None


@st.cache_data
def load_scored() -> pl.DataFrame | None:
    files = sorted((PREDICTIONS / "scored").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed") if files else None


@st.cache_data
def load_backtest_preds() -> pl.DataFrame | None:
    return pl.read_parquet(BACKTEST_PREDS) if BACKTEST_PREDS.exists() else None


@st.cache_data(ttl=600)
def load_lines(stem: str) -> pl.DataFrame | None:
    """Archived sportsbook props for the week, joined to the context model's projections."""
    from src.ingest.odds import load_props
    from src.predict.lines import compare
    s, w = stem.split("_wk")
    props = load_props(int(s), int(w))
    log = load_week(stem)
    if props is None or CHALLENGER not in log["model"].unique().to_list():
        return None
    return compare(log, props, load_report("residuals_half_ppr"), CHALLENGER)


def default_model(models: list[str]) -> int:
    for m in (PRIMARY_MODEL, CHALLENGER, BASELINE):
        if m in models:
            return models.index(m)
    return 0


def matchup_label(rank) -> str:
    if rank is None:
        return "—"
    r = int(rank)
    tag = "soft" if r <= 8 else "tough" if r >= 25 else "neutral"
    return f"{tag} ({r}/32)"


def trend_arrow(v) -> str:
    if v is None:
        return "—"
    return "▲ rising" if v >= 0.5 else "▼ falling" if v <= -0.5 else "► steady"


def week_controls(key: str, with_position: bool = True):
    stems = week_logs()
    cols = st.columns([1, 1, 1, 2] if with_position else [1, 1, 1])
    stem = cols[0].selectbox("Week", stems, format_func=week_label, key=f"{key}_week")
    log = load_week(stem)
    models = sorted(log["model"].unique())
    model = cols[1].selectbox("Model", models, index=default_model(models), key=f"{key}_model",
                              help=f"{CHALLENGER} is the context model (matchup, trends, lines, availability); "
                                   "avg_* are the simple averages it's measured against.")
    fmt = cols[2].selectbox("Scoring", FORMATS, index=FORMATS.index("half_ppr"), format_func=FORMAT_LABELS.get,
                            key=f"{key}_fmt")
    pos = cols[3].radio("Position", POS_CHOICES, horizontal=True, key=f"{key}_pos") if with_position else None
    return stem, log, model, fmt, pos


# ---------------------------------------------------------------- 1. Fantasy rankings
def tab_rankings() -> None:
    if not week_logs():
        st.info("No projection logs yet. Run `make predict` to create one in predictions/.")
        return
    stem, log, model, fmt, pos = week_controls("rk")
    fp = f"fp_{fmt}"
    df = log.filter(pl.col("model") == model)
    df = df.filter(pl.col("fantasy_pos").is_in(["RB", "WR", "TE"] if pos == "FLEX" else [pos]))

    c1, c2, c3 = st.columns([2, 1, 1])
    teams = sorted(log["team"].drop_nulls().unique())
    team_sel = c1.multiselect("Teams", teams, placeholder="All teams", key="rk_teams")
    hide_doubtful = c2.toggle("Hide doubtful players", value=True,
                              help="Doubtful players usually don't play. Players ruled Out are never projected.")
    top_n = c3.slider("Show top", 10, 60, 30 if pos in ("RB", "WR", "FLEX") else 20, step=5, key="rk_top")
    if team_sel:
        df = df.filter(pl.col("team").is_in(team_sel))
    if hide_doubtful:
        df = df.filter((pl.col("injury_status") != "Doubtful") | pl.col("injury_status").is_null())
    df = df.sort(fp, descending=True).with_row_index("rank", offset=1)

    out = load_context(stem, "out")
    logged = log["logged_at"].max()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Players ranked", f"{df.height:,}")
    k2.metric("Ruled out (not projected)", f"{out.height if out is not None else 0}")
    k3.metric("Logged at (UTC)", f"{logged:%a %b %d %H:%M}" if logged else "n/a")
    k4.metric("Logged before kickoff", f"{log['pre_kickoff'].mean():.0%}")
    if df.height == 0:
        st.warning("No players match these filters.")
        return

    top = df.head(top_n).with_columns((pl.col("player_name") + " (" + pl.col("team") + ")").alias("label"))
    has_range = fmt == "half_ppr" and f"{fp}_lo" in top.columns and top[f"{fp}_lo"].null_count() < top.height
    fig = go.Figure()
    for p in POSITIONS:
        t = top.filter(pl.col("fantasy_pos") == p)
        if t.height == 0:
            continue
        kw = {}
        if has_range:
            kw["error_x"] = dict(type="data", symmetric=False, array=(t[f"{fp}_hi"] - t[fp]).to_list(),
                                 arrayminus=(t[fp] - t[f"{fp}_lo"]).to_list(), color=NEUTRAL, thickness=1.5, width=0)
        fig.add_bar(x=t[fp].to_list(), y=t["label"].to_list(), orientation="h", name=p, marker_color=POS_COLORS[p],
                    marker_line_width=0, customdata=t.select(
                        "opponent", pl.col(f"{fp}_lo" if has_range else fp).alias("_lo"),
                        pl.col(f"{fp}_hi" if has_range else fp).alias("_hi")).rows(),
                    hovertemplate="%{y}<br>vs %{customdata[0]}<br>projected %{x:.1f}"
                                  + ("<br>range %{customdata[1]:.1f}–%{customdata[2]:.1f}" if has_range else "")
                                  + "<extra></extra>", **kw)
    fig.update_layout(barmode="overlay", yaxis=dict(categoryorder="array", categoryarray=top["label"].to_list()[::-1]),
                      title=f"Top {top.height} {pos} projections, {FORMAT_LABELS[fmt]} ({model})"
                            + (" — whiskers: 10th to 90th percentile outcome" if has_range else ""),
                      xaxis_title=f"Projected {FORMAT_LABELS[fmt]} points")
    st.plotly_chart(style(fig, height=max(380, 21 * top.height + 90)), width="stretch")

    vol_col = pl.when(pl.col("fantasy_pos") == "QB").then(pl.col("attempts")).when(
        pl.col("fantasy_pos") == "RB").then(pl.col("carries")).otherwise(pl.col("targets"))
    trend_col = pl.when(pl.col("fantasy_pos") == "QB").then(pl.col("trend_attempts")).when(
        pl.col("fantasy_pos") == "RB").then(pl.col("trend_carries")).otherwise(pl.col("trend_targets"))
    has = set(df.columns)
    table = df.select(
        "rank", "player_name", "fantasy_pos", "team",
        (pl.when(pl.col("is_home") == 1).then(pl.lit("vs ")).otherwise(pl.lit("@ ")) + pl.col("opponent")).alias("opp"),
        fp,
        *([(pl.col(f"{fp}_lo").round(1).cast(str) + "–" + pl.col(f"{fp}_hi").round(1).cast(str)).alias("range")]
          if f"{fp}_lo" in has else []),
        vol_col.alias("volume"),
        (trend_col.map_elements(trend_arrow, return_dtype=pl.Utf8).alias("trend") if "trend_targets" in has
         else pl.lit("—").alias("trend")),
        (pl.col("dvp_fp_rank").map_elements(matchup_label, return_dtype=pl.Utf8).alias("matchup")
         if "dvp_fp_rank" in has else pl.lit("—").alias("matchup")),
        "implied_total", "team_line_margin",
        pl.col("injury_status").fill_null(""),
        *([pl.col("ecr_pos_rank")] if "ecr_pos_rank" in has else []),
    )
    st.dataframe(
        table.to_pandas(), hide_index=True, width="stretch", height=min(36 * table.height + 40, 720),
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "player_name": "Player", "fantasy_pos": "Pos", "team": "Team", "opp": "Opp",
            fp: st.column_config.NumberColumn("Proj pts", format="%.1f"),
            "range": st.column_config.TextColumn("Range (10–90%)", help="10th to 90th percentile outcome, from the model's past misses"),
            "volume": st.column_config.NumberColumn("Proj volume", format="%.1f",
                                                    help="QB pass attempts, RB carries, WR/TE targets"),
            "trend": st.column_config.TextColumn("Last-5 volume trend"),
            "matchup": st.column_config.TextColumn("Matchup", help="Opponent's rank in fantasy points allowed to the "
                                                   "position, recent games weighted most (1 = most allowed)"),
            "implied_total": st.column_config.NumberColumn("Team implied pts", format="%.1f"),
            "team_line_margin": st.column_config.NumberColumn("Spread", format="%+.1f", help="Positive = favored"),
            "injury_status": "Injury",
            "ecr_pos_rank": st.column_config.NumberColumn("Expert rank", help="FantasyPros expert consensus positional rank"),
        },
    )
    c1, c2 = st.columns([1, 3])
    c1.download_button("Download as CSV", df.drop("kickoff_utc", "logged_at", strict=False).write_csv(),
                       f"{stem}_{model}_{fmt}_{pos}.csv", "text/csv")
    if out is not None and out.height:
        with c2.expander(f"Ruled out this week ({out.height}) — not projected"):
            st.dataframe(out.sort("fp_half_ppr_last5", descending=True, nulls_last=True).select(
                "player_name", "fantasy_pos", "team", "injury", pl.col("fp_half_ppr_last5").round(1)).to_pandas(),
                hide_index=True, width="stretch",
                column_config={"fp_half_ppr_last5": "Avg half-PPR pts, last 5 games"})


# ---------------------------------------------------------------- 2. Player outlook
def tab_player_week() -> None:
    if not week_logs():
        st.info("No projection logs yet. Run `make predict`.")
        return
    stem, log, model, fmt, _ = week_controls("pw", with_position=False)
    fp = f"fp_{fmt}"
    df = log.filter(pl.col("model") == model).sort(fp, descending=True).with_columns(
        pl.col(fp).rank("ordinal", descending=True).over("fantasy_pos").cast(pl.Int32).alias("pos_rank"))
    labels = {r["player_id"]: f"{r['player_name']} — {r['fantasy_pos']}{r['pos_rank']}, {r['team']} "
                              f"({r[fp]:.1f} pts)" for r in df.iter_rows(named=True)}
    pid = st.selectbox("Player (type to search; sorted by projection)", list(labels), format_func=labels.get, key="pw_player")
    r = df.filter(pl.col("player_id") == pid).row(0, named=True)
    pos = r["fantasy_pos"]
    has = set(df.columns)

    title = f"{r['player_name']} ({pos}, {r['team']}) {'vs' if r['is_home'] else '@'} {r['opponent']}"
    st.subheader(title)
    if r.get("injury_status"):
        st.warning(f"Injury report: **{r['injury_status']}**" + (f" ({r['injury']})" if r.get("injury") else ""))

    k = st.columns(5)
    k[0].metric(f"Projected {FORMAT_LABELS[fmt]}", f"{r[fp]:.1f}")
    if r.get(f"{fp}_lo") is not None:
        k[1].metric("Floor / ceiling", f"{r[f'{fp}_lo']:.1f} / {r[f'{fp}_hi']:.1f}", help="10th / 90th percentile outcome")
    k[2].metric("Position rank", f"{pos}{r['pos_rank']}")
    if r.get("ecr_pos_rank") is not None:
        gap = r["ecr_pos_rank"] - r["pos_rank"]
        k[3].metric("Expert rank (FantasyPros)", f"{pos}{r['ecr_pos_rank']}",
                    delta=(f"model ranks him {abs(gap)} spot{'s' * (abs(gap) != 1)} "
                           f"{'higher' if gap > 0 else 'lower'}") if gap else None, delta_color="off")
    vs, vlabel = VOLUME[pos]
    k[4].metric(f"Projected {vlabel.lower()}", f"{r[vs]:.1f}")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Matchup and game setting**")
        rows = [
            ("Opponent vs position", matchup_label(r.get("dvp_fp_rank")) +
             (f" · allows {r['dvp_fp_half_ppr_idx'] - 1:+.0%} fantasy pts vs avg" if r.get("dvp_fp_half_ppr_idx") else "")),
            ("Team implied points", f"{r['implied_total']:.1f}" if r.get("implied_total") is not None else "—"),
            ("Spread", f"{r['team_line_margin']:+.1f} ({'favored' if (r['team_line_margin'] or 0) > 0 else 'underdog'})"
             if r.get("team_line_margin") is not None else "—"),
            ("Game total (O/U)", f"{r['total_line']:.1f}" if r.get("total_line") is not None else "—"),
            ("Rest days", f"{r['game_rest_days']:.0f} ({r['game_rest_diff']:+.0f} vs opponent)"
             if r.get("game_rest_days") is not None else "—"),
            ("Venue", ("Home" if r["is_home"] else "Away") + (", indoors" if r.get("game_indoor") else ", outdoors")
             + (", division game" if r.get("game_div") else "") + (", primetime" if r.get("game_primetime") else "")),
            ("Teammates newly out", f"{r['avail_vacated_target_share']:.0%} of targets, "
                                    f"{r['avail_vacated_carry_share']:.0%} of carries up for grabs"
             if r.get("avail_vacated_target_share") is not None else "—"),
            ("Starting QB out", "Yes" if r.get("avail_qb_out") else "No"),
        ]
        st.dataframe(pl.DataFrame(rows, schema=["Factor", "This week"], orient="row").to_pandas(),
                     hide_index=True, width="stretch")
    with right:
        own = [g for g in ("Recent form", "Role & usage") if r.get(f"why_{g}") is not None]
        ctxg = [g for g in WHY_GROUPS if g not in own and r.get(f"why_{g}") is not None]
        if ctxg:
            base = 1.0
            for g in own:
                base *= 1 + r[f"why_{g}"]
            vals = sorted(((g, r[f"why_{g}"]) for g in ctxg), key=lambda x: abs(x[1]), reverse=True)
            fig = go.Figure(go.Bar(
                x=[v * 100 for _, v in vals][::-1], y=[g for g, _ in vals][::-1], orientation="h",
                marker_color=[UP if v >= 0 else DOWN for _, v in vals][::-1], marker_line_width=0,
                hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
            fig.add_vline(x=0, line_color=NEUTRAL, line_width=1)
            fig.update_layout(title=f"Why: what moves his projected {vlabel.lower()} this week",
                              xaxis_title=f"% change in projected {vlabel.lower()}")
            st.plotly_chart(style(fig, 330), width="stretch")
            st.caption(f"His own recent form and role put him at {base - 1:+.0%} {vlabel.lower()} vs a typical {pos}. "
                       "The bars are what this week's context adds on top: matchup, game script (Vegas), "
                       "teammates in or out, trend, venue. From the context model's breakdown of its own "
                       "prediction (SHAP values). Blue raises the projection, red lowers it.")
        else:
            st.info("The 'why' breakdown comes with the context model (gbm_context).")

    recent = load_context(stem, "recent")
    if recent is not None:
        g = recent.filter(pl.col("player_id") == pid).sort("season", "week")
        if g.height:
            st.markdown(f"**Last {g.height} games and this week's projection**")
            stats = list(RELEVANT_STATS[pos])
            tbl = g.select(
                (pl.col("season").cast(str) + " wk" + pl.col("week").cast(str)).alias("game"), "opponent",
                pl.col("snap_share"), *[pl.col(s) for s in stats], pl.col(fp))
            proj = pl.DataFrame({"game": ["This week (proj.)"], "opponent": [r["opponent"]],
                                 "snap_share": [None], 
                                 **{s: [r[s]] for s in stats}, fp: [r[fp]]})
            avg = tbl.select(pl.lit("Last-5 average").alias("game"), pl.lit("").alias("opponent"),
                             *[pl.col(c).mean() for c in ["snap_share", *stats, fp]])
            full = pl.concat([tbl, avg, proj], how="vertical_relaxed")
            st.dataframe(full.to_pandas(), hide_index=True, width="stretch", column_config={
                "game": "Game", "opponent": "Opp", "snap_share": st.column_config.NumberColumn("Snap %", format="percent"),
                fp: st.column_config.NumberColumn(f"{FORMAT_LABELS[fmt]} pts", format="%.1f"),
                **{s: st.column_config.NumberColumn(STAT_LABELS.get(s, s), format="%.1f") for s in stats}})

            c1, c2 = st.columns(2)
            games = tbl["game"].to_list()
            for col, measure, label in ((c1, vs, vlabel), (c2, fp, f"{FORMAT_LABELS[fmt]} points")):
                fig = go.Figure()
                fig.add_bar(x=games, y=g[measure].to_list(), name="Actual", marker_color=NEUTRAL, marker_line_width=0,
                            hovertemplate="%{x}: %{y:.1f}<extra></extra>")
                err = None
                if measure == fp and r.get(f"{fp}_lo") is not None:
                    err = dict(type="data", symmetric=False, array=[r[f"{fp}_hi"] - r[fp]],
                               arrayminus=[r[fp] - r[f"{fp}_lo"]], color=NEUTRAL)
                fig.add_bar(x=["This week"], y=[r[measure]], name="Projected", marker_color=UP, marker_line_width=0,
                            error_y=err, hovertemplate="Projected: %{y:.1f}<extra></extra>")
                fig.update_layout(title=f"{label}: last {g.height} games, then projected"
                                        + (" (whisker: 10th–90th pct)" if err else ""),
                                  yaxis_title=label, showlegend=False)
                col.plotly_chart(style(fig, 300), width="stretch")

    lines = load_lines(stem)
    if lines is not None:
        pl_lines = lines.filter(pl.col("player_id") == pid)
        st.markdown("**Sportsbook props**")
        if pl_lines.height:
            st.dataframe(lines_table(pl_lines).to_pandas(), hide_index=True, width="stretch", column_config=LINE_COLS)
        else:
            st.caption("No DraftKings / FanDuel props archived for this player this week.")


# ---------------------------------------------------------------- 3. Sportsbook lines
LINE_COLS = {
    "player_name": "Player", "stat": "Stat", "book": "Book",
    "line": st.column_config.NumberColumn("Line", format="%.1f"),
    "over_price": st.column_config.NumberColumn("Over", format="%+d"),
    "under_price": st.column_config.NumberColumn("Under", format="%+d"),
    "model_proj": st.column_config.NumberColumn("Model proj", format="%.1f"),
    "diff": st.column_config.NumberColumn("Model − line", format="%+.1f"),
    "book_p_over": st.column_config.NumberColumn("Book P(over)", format="percent", help="No-vig implied probability"),
    "model_p_over": st.column_config.NumberColumn("Model P(over)", format="percent",
                                                  help="From the model's past misses at this projection level"),
    "edge": st.column_config.NumberColumn("Edge", format="%+.1%", help="Model P(over) − book P(over)"),
}


def lines_table(df: pl.DataFrame) -> pl.DataFrame:
    return df.select("player_name", pl.col("stat").replace(STAT_LABELS), "book", "line", "over_price", "under_price",
                     "model_proj", "diff", "book_p_over", "model_p_over", "edge")


def tab_lines() -> None:
    stems = week_logs()
    if not stems:
        st.info("No projection logs yet. Run `make predict`.")
        return
    stem = st.selectbox("Week", stems, format_func=week_label, key="ln_week")
    lines = load_lines(stem)
    if lines is None:
        st.info(
            "No sportsbook props archived for this week yet. To compare with DraftKings and FanDuel:\n\n"
            "1. Get a free API key at https://the-odds-api.com (500 credits a month; a full week costs about 112).\n"
            "2. Run `make lines` in a terminal before the games. It asks for the key and caches it for a few hours "
            "(or set `ODDS_API_KEY`).\n"
            "3. Re-run `make lines` closer to kickoff for sharper lines, then refresh this page.\n\n"
            "Lines are stored locally in `data/raw/odds_props/` and aren't committed to the repo.")
        return
    st.caption("DraftKings and FanDuel player props (latest pull before each game) next to the context model. "
               "Book P(over) has the vig removed. Model P(over) comes from the model's own past misses. "
               "Treat edges as a research signal, not betting advice: books are hard to beat, and this comparison "
               "is graded going forward in Live results.")
    c1, c2, c3 = st.columns([2, 1, 1])
    stats = sorted(lines["stat"].unique())
    stat_sel = c1.multiselect("Stats", stats, default=stats, format_func=lambda s: STAT_LABELS.get(s, s))
    books = sorted(lines["book"].unique())
    book_sel = c2.multiselect("Books", books, default=books)
    min_edge = c3.slider("Min |edge|", 0.0, 0.2, 0.0, 0.01, format="%.2f")
    d = lines.filter(pl.col("stat").is_in(stat_sel) & pl.col("book").is_in(book_sel)
                     & (pl.col("edge").abs().fill_null(0) >= min_edge)).sort(pl.col("edge").abs(), descending=True,
                                                                              nulls_last=True)
    k1, k2, k3 = st.columns(3)
    k1.metric("Props", f"{d.height:,}")
    k2.metric("Model above the line", f"{(d['diff'] > 0).mean():.0%}" if d.height else "—")
    k3.metric("Median |model − line|", f"{d['diff'].abs().median():.1f}" if d.height else "—")
    st.dataframe(lines_table(d).to_pandas(), hide_index=True, width="stretch", column_config=LINE_COLS, height=480)
    if d.height:
        s = st.selectbox("Projection vs line for", stat_sel, format_func=lambda x: STAT_LABELS.get(x, x))
        p = d.filter(pl.col("stat") == s)
        fig = px.scatter(p.to_pandas(), x="line", y="model_proj", color="fantasy_pos", hover_name="player_name",
                         hover_data={"book": True, "edge": ":+.1%"}, color_discrete_map=POS_COLORS,
                         category_orders={"fantasy_pos": POSITIONS},
                         labels={"line": "Sportsbook line", "model_proj": "Model projection", "fantasy_pos": "Position"},
                         title=f"{STAT_LABELS.get(s, s)}: model projection vs sportsbook line (dotted: equal)")
        hi = float(max(p["line"].max(), p["model_proj"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=hi, y1=hi, line=dict(color=NEUTRAL, dash="dot", width=1))
        st.plotly_chart(style(fig, 440), width="stretch")


# ---------------------------------------------------------------- 4. Model evaluation
def tab_eval() -> None:
    pw, se = load_report("backtest_position_week_half_ppr"), load_report("backtest_stat_errors_half_ppr")
    if pw is None:
        st.info("No backtest summary found. Run `make backtest` to create reports/data/.")
        return
    colors = model_colors(pw["model"].unique())
    paired = load_report("eval_paired_half_ppr")
    st.caption("Walk-forward backtest, half-PPR, 2019 to now. Every week is predicted by models trained only on "
               "earlier weeks. The context model was designed looking only at 2019-2023; 2024 onward is the "
               "holdout, the honest test.")

    if paired is not None:
        st.subheader(f"Context model vs the best simple average ({BASELINE})")
        hold = paired.filter(pl.col("period").str.starts_with("Holdout"))
        k = st.columns(3)
        for col, metric, fmt_s, better in ((k[0], "mae", "{:+.2f} pts", "lower"), (k[1], "spearman", "{:+.3f}", "higher"),
                                          (k[2], "top_n_hit", "{:+.1%}", "higher")):
            row = hold.filter(pl.col("metric") == metric)
            if row.height:
                x = row.row(0, named=True)
                col.metric(f"Holdout {METRIC_SHORT[metric]} change", fmt_s.format(x["diff"]),
                           delta=f"wins {x['challenger_win_rate']:.0%} of position-weeks (ties excluded)",
                           delta_color="off", help=f"{CHALLENGER} minus {BASELINE}; {better} is better. "
                                                   f"95% CI {fmt_s.format(x['ci_lo'])} to {fmt_s.format(x['ci_hi'])}")
        st.dataframe(paired.to_pandas(), hide_index=True, width="stretch", column_config={
            "diff": st.column_config.NumberColumn(f"{CHALLENGER} − {BASELINE}", format="%+.4f"),
            "ci_lo": st.column_config.NumberColumn("95% CI low", format="%+.4f"),
            "ci_hi": st.column_config.NumberColumn("95% CI high", format="%+.4f"),
            "challenger_win_rate": st.column_config.NumberColumn("Win rate (ties excluded)", format="percent"),
            "ties": "Ties"})

    c1, c2 = st.columns([1, 2])
    metric = c1.selectbox("Metric", list(METRIC_LABELS), format_func=METRIC_LABELS.get)
    order = [m for m in MODEL_ORDER if m in pw["model"].unique().to_list()]
    models = c2.multiselect("Models", order, default=[m for m in (CHALLENGER, BASELINE, "avg_shrunk") if m in order])
    sub = pw.filter(pl.col("model").is_in(models))
    if sub.height:
        left, right = st.columns(2)
        fig = px.line(summarize(sub, ["season"]).to_pandas(), x="season", y=metric, color="model", markers=True,
                      color_discrete_map=colors, category_orders={"model": order},
                      labels={metric: METRIC_LABELS[metric], "season": "Season"}, title=f"{METRIC_SHORT[metric]} by season")
        fig.add_vrect(x0=2023.5, x1=2026.5, fillcolor=NEUTRAL, opacity=0.08, line_width=0, annotation_text="holdout",
                      annotation_position="top left")
        fig.update_xaxes(dtick=1)
        left.plotly_chart(style(fig), width="stretch")
        fig = px.bar(summarize(sub, ["fantasy_pos"]).to_pandas(), x="fantasy_pos", y=metric, color="model",
                     barmode="group", color_discrete_map=colors, category_orders={"fantasy_pos": POSITIONS, "model": order},
                     labels={metric: METRIC_LABELS[metric], "fantasy_pos": "Position"}, title=f"{METRIC_SHORT[metric]} by position")
        right.plotly_chart(style(fig), width="stretch")

    seg = load_report("eval_segments_half_ppr")
    if seg is not None:
        st.subheader("Does the context help where it should?")
        w = seg.pivot(on="model", index="segment", values="mae").join(
            seg.filter(pl.col("model") == CHALLENGER).select("segment", "player_games"), on="segment").with_columns(
            (pl.col(CHALLENGER) / pl.col(BASELINE) - 1).alias("change")).sort("change")
        fig = go.Figure(go.Bar(
            x=(w["change"] * 100).to_list(), y=w["segment"].to_list(), orientation="h",
            marker_color=[UP if v < 0 else DOWN for v in w["change"].to_list()], marker_line_width=0,
            customdata=w.select(BASELINE, CHALLENGER, "player_games").rows(),
            hovertemplate="%{y}<br>%{x:+.1f}%<br>MAE %{customdata[0]:.2f} → %{customdata[1]:.2f}"
                          "<br>%{customdata[2]:,} player-games<extra></extra>"))
        fig.update_layout(title=f"Fantasy-point MAE, {CHALLENGER} vs {BASELINE}, by situation (blue = context model better)",
                          xaxis_title="% change in MAE", yaxis=dict(autorange="reversed"))
        st.plotly_chart(style(fig, 460), width="stretch")

    cal = load_report("eval_calibration_half_ppr")
    if cal is not None:
        st.subheader("Calibration: when it projects X, do players score X?")
        c1, c2 = st.columns([1, 1])
        p = c1.radio("Position ", POSITIONS, horizontal=True, key="cal_pos")
        measure = c2.radio("Measure", ["fantasy points", VOLUME[p][0]], horizontal=True, key="cal_measure")
        cc = cal.filter((pl.col("fantasy_pos") == p) & (pl.col("measure") == measure))
        fig = px.line(cc.to_pandas(), x="projected", y="actual", color="model", markers=True, color_discrete_map=colors,
                      category_orders={"model": order}, hover_data={"decile": True, "n": ":,"},
                      labels={"projected": f"Mean projected ({measure})", "actual": f"Mean actual ({measure})"},
                      title=f"{p}: projected vs actual by projection decile (dotted: perfect calibration)")
        hi = float(cc.select(pl.max_horizontal("projected", "actual")).max().item() or 1)
        fig.add_shape(type="line", x0=0, y0=0, x1=hi, y1=hi, line=dict(color=NEUTRAL, dash="dot", width=1))
        st.plotly_chart(style(fig, 400), width="stretch")

    imp = load_report("eval_importance")
    if imp is not None:
        st.subheader("What drives the volume projections")
        g = (imp.filter(pl.col("stat").is_in(["attempts", "carries", "targets"]))
             .group_by("stat", "group").agg(pl.col("gain_share").sum())
             .with_columns(pl.col("stat").replace({"attempts": "QB pass attempts", "carries": "RB carries",
                                                   "targets": "WR/TE/RB targets"})))
        fig = px.bar(g.to_pandas(), x="gain_share", y="group", color="stat", barmode="group", orientation="h",
                     color_discrete_sequence=SERIES[:3], labels={"gain_share": "Share of model gain", "group": ""},
                     title="Feature groups by share of the model's total gain (latest fit)")
        fig.update_layout(yaxis=dict(categoryorder="total ascending"))
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 420), width="stretch")

    if se is not None:
        st.subheader("Per-stat error")
        c1, c2 = st.columns([1, 1])
        m = c1.selectbox("Model ", order, key="se_model")
        kind = c2.radio("Show", ["bias", "mae"], horizontal=True,
                        format_func={"bias": "Bias (projected − actual)", "mae": "MAE"}.get)
        s = se.filter(pl.col("model") == m)
        stats = list(dict.fromkeys(x for p in POSITIONS for x in RELEVANT_STATS[p]))
        grid = s.pivot(on="stat", index="fantasy_pos", values=kind).to_pandas().set_index("fantasy_pos")
        grid = grid.reindex(index=POSITIONS, columns=[c for c in stats if c in grid.columns])
        if kind == "bias":
            means = s.pivot(on="stat", index="fantasy_pos", values="actual_mean").to_pandas().set_index("fantasy_pos")
            rel = (grid / means.reindex_like(grid)).astype(float)
            lim = float(max(0.05, min(0.5, rel.abs().max().max())))
            fig = px.imshow(rel, color_continuous_scale=["#1757ac", "#84b9f3", "#efefef", "#f48b8c", "#b62526"],
                            zmin=-lim, zmax=lim, aspect="auto", labels=dict(color="bias / actual mean"),
                            title=f"Bias relative to the actual mean, {m} (red = over-projects, blue = under)")
            fig.update_traces(text=grid.map(lambda v: "" if v != v else f"{v:+.2f}").values, texttemplate="%{text}",
                              hovertemplate="%{y} %{x}<br>bias %{text}<br>relative %{z:.1%}<extra></extra>")
        else:
            fig = px.imshow(grid.astype(float), color_continuous_scale=["#cce3fd", "#519ced", "#0e3d7e"],
                            aspect="auto", labels=dict(color="MAE"), title=f"Per-stat MAE (per player-game), {m}")
            fig.update_traces(text=grid.map(lambda v: "" if v != v else f"{v:.2f}").values, texttemplate="%{text}")
        fig.update_xaxes(title="", tickangle=-30)
        fig.update_yaxes(title="")
        st.plotly_chart(style(fig, 320), width="stretch")
        with st.expander("Table view"):
            st.dataframe(s.to_pandas(), hide_index=True, width="stretch")
    with st.expander("Overall summary table"):
        st.dataframe(summarize(pw).sort("mae").to_pandas(), hide_index=True, width="stretch")


# ---------------------------------------------------------------- 5. Live results
def tab_live() -> None:
    rows = load_scored()
    if rows is None:
        st.info("No weeks have been scored yet. After a logged week's games are played, run `make score`; "
                "graded weeks appear here (from predictions/scored/). If you archived sportsbook props for that "
                "week, the lines get graded too.")
        return
    colors = model_colors(rows["model"].unique())
    played = rows.filter(~pl.col("did_not_play"))
    pw = position_week_metrics(played)
    st.caption("Projections logged before kickoff, graded against what happened. Players who were projected "
               "but didn't play are left out of the metrics and counted on the right.")
    left, right = st.columns([2, 1])
    left.dataframe(summarize(pw).sort("mae").to_pandas(), hide_index=True, width="stretch")
    dnp = rows.group_by("model").agg(pl.col("did_not_play").sum().alias("projected but did not play")).sort("model")
    right.dataframe(dnp.to_pandas(), hide_index=True, width="stretch")
    weekly = summarize(pw, ["season", "week"]).with_columns(
        (pl.col("season").cast(str) + " wk" + pl.col("week").cast(str)).alias("week_label")).sort("season", "week")
    fig = px.line(weekly.to_pandas(), x="week_label", y="mae", color="model", markers=True,
                  color_discrete_map=colors, labels={"mae": "MAE (fantasy pts)", "week_label": ""},
                  title="Live MAE by week")
    st.plotly_chart(style(fig), width="stretch")

    if "ecr_pos_rank" in rows.columns:
        both = played.filter((pl.col("model") == CHALLENGER) & pl.col("ecr_pos_rank").is_not_null())
        if both.height:
            ecr = both.with_columns(pl.lit("fantasypros_ecr").alias("model"),
                                    (-pl.col("ecr_pos_rank")).cast(pl.Float64).alias("pred"))
            st.markdown("**Rankings vs FantasyPros experts** (same players; MAE doesn't apply to a rank)")
            st.dataframe(summarize(position_week_metrics(pl.concat([both, ecr], how="diagonal_relaxed")))
                         .select("model", "position_weeks", "spearman", "top_n_hit").to_pandas(),
                         hide_index=True, width="stretch")

    graded_dir = ROOT / "data" / "processed" / "lines_scored"
    files = sorted(graded_dir.glob("*.parquet")) if graded_dir.exists() else []
    if files:
        g = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
        st.markdown("**Sportsbook lines vs the model, graded** (lean = side of the line the model favored; "
                    "about 52.4% breaks even at -110)")
        st.dataframe(g.group_by("stat").agg(
            pl.len().alias("props"), pl.col("line_abs_err").mean().alias("book line MAE"),
            pl.col("model_abs_err").mean().alias("model MAE"), pl.col("lean_correct").mean().alias("lean hit rate"),
        ).sort("stat").to_pandas(), hide_index=True, width="stretch")

    weeks = weekly["week_label"].unique(maintain_order=True).to_list()
    wk = st.selectbox("Projected vs actual for week", weeks[::-1])
    s, w = wk.split(" wk")
    model = CHALLENGER if CHALLENGER in rows["model"].unique().to_list() else BASELINE
    pts = played.filter((pl.col("season") == int(s)) & (pl.col("week") == int(w)) & (pl.col("model") == model))
    if pts.height:
        fig = px.scatter(pts.to_pandas(), x="pred", y="actual", color="fantasy_pos", color_discrete_map=POS_COLORS,
                         hover_name="player_name", category_orders={"fantasy_pos": POSITIONS},
                         labels={"pred": "Projected pts", "actual": "Actual pts", "fantasy_pos": "Position"},
                         title=f"Projected vs actual, {wk} ({model})")
        hi = float(max(pts["pred"].max(), pts["actual"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=hi, y1=hi, line=dict(color=NEUTRAL, dash="dot", width=1))
        st.plotly_chart(style(fig, 460), width="stretch")


# ---------------------------------------------------------------- 6. Player history
def tab_history() -> None:
    preds = load_backtest_preds()
    if preds is None:
        st.info("This tab uses the full backtest predictions, which aren't committed (they're large). "
                "Build them locally with `make backfill` then `make backtest`.")
        return
    model = CHALLENGER if CHALLENGER in preds["model"].unique().to_list() else BASELINE
    players = (preds.filter(pl.col("model") == model).group_by("player_id")
               .agg(pl.col("player_name").last(), pl.col("fantasy_pos").last(), pl.col("team").last(),
                    pl.col("actual").sum().alias("total")).sort("total", descending=True))
    labels = {r["player_id"]: f"{r['player_name']} ({r['fantasy_pos']}, {r['team']})" for r in players.iter_rows(named=True)}
    c1, c2 = st.columns([2, 1])
    pid = c1.selectbox("Player (sorted by total fantasy points since 2019)", list(labels), format_func=labels.get)
    seasons = sorted(preds["season"].unique())
    season = c2.selectbox("Season", ["All"] + seasons[::-1])
    p = preds.filter((pl.col("player_id") == pid) & pl.col("model").is_in([model, BASELINE]))
    if season != "All":
        p = p.filter(pl.col("season") == season)
    p = p.sort("season", "week").with_columns(
        (pl.col("season").cast(str) + " wk" + pl.col("week").cast(str)).alias("game"))
    if p.height == 0:
        st.warning("No games for that selection.")
        return
    m = p.filter(pl.col("model") == model)
    k1, k2, k3 = st.columns(3)
    k1.metric("Games", m.height)
    k2.metric("Avg actual pts", f"{m['actual'].mean():.1f}")
    k3.metric(f"Avg abs error ({model})", f"{(m['pred'] - m['actual']).abs().mean():.1f}")
    actual = m.select("game", "opponent", pl.lit("Actual").alias("series"), pl.col("actual").alias("points"))
    proj = p.select("game", "opponent", ("Projected (" + pl.col("model") + ")").alias("series"), pl.col("pred").alias("points"))
    long = pl.concat([actual, proj])
    fig = px.line(long.to_pandas(), x="game", y="points", color="series", markers=True,
                  color_discrete_sequence=[NEUTRAL, SERIES[0], SERIES[1]], hover_data={"opponent": True},
                  labels={"points": "Half-PPR points", "game": ""}, title=f"{labels[pid]}: projected vs actual")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(nticks=20)
    st.plotly_chart(style(fig, 420), width="stretch")


# ---------------------------------------------------------------- page
st.set_page_config(page_title="NFL fantasy projections", page_icon="🏈", layout="wide")
st.title("NFL fantasy projections")
tabs = st.tabs(["Fantasy rankings", "Player outlook", "Sportsbook lines", "Model evaluation", "Live results",
                "Player history"])
with tabs[0]:
    tab_rankings()
with tabs[1]:
    tab_player_week()
with tabs[2]:
    tab_lines()
with tabs[3]:
    tab_eval()
with tabs[4]:
    tab_live()
with tabs[5]:
    tab_history()
