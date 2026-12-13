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
STAT_SHORT = {"attempts": "pass att", "completions": "comp", "passing_yards": "pass yds", "passing_tds": "pass TDs",
              "passing_interceptions": "INTs", "carries": "carries", "rushing_yards": "rush yds",
              "receptions": "rec", "receiving_yards": "rec yds"}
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


TIER_STYLE = {  # background, text; status-style green for edges, amber for "check the news"
    "Strong": ("#c3ebcc", "#0b5d1e"), "Lean": ("#e6f6e9", "#1d6b33"),
    "Check news": ("#fcebc6", "#7a4f00"), "Pass": ("", ""),
}
TIER_LABEL = {"Strong": "●● Strong", "Lean": "● Lean", "Check news": "⚠ Check news", "Pass": "Pass"}
SHOW = {"All props": None, "Edges only (Strong + Lean)": ["Strong", "Lean"], "Strong only": ["Strong"],
        "Check news": ["Check news"]}
PICK_COLS = {
    "Tier": st.column_config.TextColumn("Tier", width=125),
    "Player": st.column_config.TextColumn("Player"),
    "Pos": st.column_config.TextColumn("Pos", width="small"),
    "Game": st.column_config.TextColumn("Game", width="small"),
    "Pick": st.column_config.TextColumn("Pick", help="The side of the line the model favors"),
    "Best price": st.column_config.TextColumn("Best price", help="The book with the better line or price for this side"),
    "Model": st.column_config.NumberColumn("Model proj", format="%.1f"),
    "Book %": st.column_config.NumberColumn("Market chance", format="%.0f%%",
                                            help="The other books' average fair chance for this side at this line"),
    "Model %": st.column_config.NumberColumn("Model chance", format="%.0f%%",
                                             help="The model's chance for this side, from its own past misses, "
                                                  "adjusted for its average lean on this stat"),
    "Our %": st.column_config.NumberColumn("Our chance", format="%.0f%%",
                                           help="Market chance + K × (model − market); K learned from settled bets"),
    "Edge": st.column_config.NumberColumn("Edge", format="%+.1f pts",
                                          help="Our chance − the price's break-even chance (vig included)"),
    "Last 5": st.column_config.TextColumn("Last 5", help="Games this season that cleared this side of the line"),
    "Other book": st.column_config.TextColumn("Other books"),
}


def _price(p) -> str:
    return f"{int(p):+d}" if p is not None else "—"


def breakeven(price: float) -> float:
    """The chance a price needs to break even (vig included)."""
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def _last5(recent: pl.DataFrame | None, pid: str, stat: str) -> list[tuple[str, float]]:
    if recent is None or stat not in recent.columns:
        return []
    g = recent.filter(pl.col("player_id") == pid).sort("season", "week").tail(5)
    return [(f"{s} wk{w}", float(v)) for s, w, v in g.select("season", "week", stat).iter_rows() if v is not None]


def _hits(games, side: str, line: float) -> str:
    if not games:
        return "—"
    n = sum((v > line) if side == "Over" else (v < line) for _, v in games)
    return f"{n}/{len(games)}"


def pick_table(p: pl.DataFrame, recent) -> pl.DataFrame:
    rows = []
    for r in p.iter_rows(named=True):
        games = _last5(recent, r["player_id"], r["stat"])
        rows.append({
            "Tier": TIER_LABEL[r["tier"]], "Player": r["player_name"], "Pos": r["fantasy_pos"],
            "Game": f"{r['team']} v {r['opponent']}",
            "Pick": f"{r['side']} {r['line']:g} {STAT_SHORT.get(r['stat'], r['stat'])}",
            "Best price": f"{r['book']} {_price(r['price'])}", "Model": r["model_proj"],
            "Book %": r["market_p"] * 100, "Model %": r["model_p"] * 100, "Our %": r["p"] * 100,
            "Edge": (r["p"] - breakeven(r["price"])) * 100,
            "Last 5": _hits(games, r["side"], r["line"]), "Other book": r["other_books"] or "—",
            "_tier": r["tier"]})
    return pl.DataFrame(rows, infer_schema_length=None)


def style_picks(df: pl.DataFrame):
    pdf = df.to_pandas()
    tiers = pdf.pop("_tier")

    def row_style(row):
        bg, fg = TIER_STYLE[tiers[row.name]]
        if not bg:
            return [""] * len(row)
        base = f"background-color: {bg}; color: {fg}"
        return [base + ("; font-weight: 600" if c in ("Tier", "Pick") else "") for c in row.index]
    return pdf.style.apply(row_style, axis=1)


def pick_cards(p: pl.DataFrame) -> None:
    top = p.filter(pl.col("tier").is_in(["Strong", "Lean"])).sort("edge", descending=True).head(4)
    if top.is_empty():
        return
    st.markdown("**Biggest edges**")
    cols = st.columns(4)
    for col, r in zip(cols, top.iter_rows(named=True)):
        bg, fg = TIER_STYLE[r["tier"]]
        col.markdown(
            f"""<div style="border-left:5px solid {fg};background:{bg};color:{fg};border-radius:6px;
            padding:10px 12px;margin-bottom:8px;line-height:1.35">
            <div style="font-size:0.75rem;font-weight:600;letter-spacing:.03em">{TIER_LABEL[r['tier']].upper()}</div>
            <div style="font-size:1.05rem;font-weight:700;color:#1b1b1b">{r['player_name']}</div>
            <div style="font-size:0.8rem;color:#444">{r['fantasy_pos']} · {r['team']} v {r['opponent']}</div>
            <div style="font-size:1rem;font-weight:600;margin-top:6px">{r['side']} {r['line']:g}
            {stat_label(r['stat'])}</div>
            <div style="font-size:0.8rem;color:#333">{r['book']} {_price(r['price'])} · our {r['p']:.0%}
            vs break-even {breakeven(r['price']):.0%} · <b>{(r['p'] - breakeven(r['price'])) * 100:+.1f} pts</b></div></div>""",
            unsafe_allow_html=True)


def stat_label(stat: str) -> str:
    return STAT_LABELS.get(stat, stat).lower().replace("tds", "TDs")


def prop_detail(r: dict, log_row: dict | None, recent, resid, gaps: list[dict]) -> None:
    """Where the edge comes from, for one pick. gaps: this player's props whose line and projection
    disagree about his role (what triggers Check news)."""
    from src.eval.uncertainty import quantiles
    stat, side, line = r["stat"], r["side"], r["line"]
    label = stat_label(stat)
    bg, fg = TIER_STYLE[r["tier"]]
    st.markdown(f"#### {r['player_name']}: {side} {line:g} {label}  "
                f"<span style='background:{bg or '#eee'};color:{fg or '#444'};padding:2px 8px;border-radius:10px;"
                f"font-size:0.8rem'>{TIER_LABEL[r['tier']]}</span>", unsafe_allow_html=True)
    news = r["tier"] == "Check news"
    if news:
        why = "; ".join(f"{stat_label(g['stat'])}: model {g['model_proj']:.1f} vs line {g['line']:g}" for g in gaps)
        st.warning("The book and the model disagree about this player's role, not just this game"
                   + (f" ({why})" if why else "") + ". That usually means news the model hasn't seen yet: a new "
                   "starter, a demotion, an injury or a snap limit. Every prop of his is flagged, because the same "
                   "news drives all of them. Check the news before reading anything into these edges; the book is "
                   "usually right.")

    k = st.columns(4)
    k[0].metric("Market chance", f"{r['market_p']:.0%}", help="The other books' average fair chance at this line "
                f"(vig removed). {r['book']}'s own: {r['book_p']:.0%}.")
    k[1].metric("Model chance", f"{r['model_p']:.0%}")
    k[2].metric("Our chance", f"{r['p']:.0%}", help=f"Market + {r['k']:.2f} × (model − market). "
                f"Break-even at {_price(r['price'])}: {breakeven(r['price']):.0%}.")
    win = r["price"] / 100 if r["price"] > 0 else 100 / -r["price"]
    k[3].metric("Pays on $100", f"+${100 * win:,.0f}",
                help=f"Profit on a $100 bet at {r['book']} {_price(r['price'])} if it hits; −$100 if it misses.")

    games = _last5(recent, r["player_id"], stat)
    left, right = st.columns([3, 2])
    with left:
        q = quantiles(resid, r["fantasy_pos"], stat, r["model_proj"], [10, 25, 50, 75, 90]) if resid is not None else None
        fig = style(go.Figure(), 250)   # style first: it sets line widths on existing traces
        if q:
            fig.add_trace(go.Scatter(x=[q[0], q[4]], y=[1, 1], mode="lines",
                                     line=dict(color="#bcd7f6", width=16), name="80% of outcomes",
                                     hovertemplate="10th–90th percentile: %{x:.1f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[q[1], q[3]], y=[1, 1], mode="lines",
                                     line=dict(color="#6fa8ea", width=16), name="Middle half",
                                     hovertemplate="25th–75th percentile: %{x:.1f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[r["model_proj"]], y=[1], mode="markers", name="Model projection",
                                 marker=dict(symbol="diamond", size=14, color=UP, line=dict(color="white", width=2)),
                                 hovertemplate="Model projection: %{x:.1f}<extra></extra>"))
        if games:
            over = [v > line for _, v in games]
            # stack games with close values instead of drawing them (and their labels) on top of each other
            width = 0.05 * max([line, r["model_proj"], *(q or []), *(v for _, v in games), 1])
            ys, placed = [], []
            for _, v in games:
                level = sum(abs(v - x) < width for x in placed)
                ys.append(0.13 * level)
                placed.append(v)
            fig.add_trace(go.Scatter(
                x=[v for _, v in games], y=ys, mode="markers+text", name="Last 5 games",
                text=[w.split(" ")[1] for w, _ in games], textposition="middle right", textfont=dict(size=10),
                marker=dict(size=12, color=["#008a17" if o else NEUTRAL for o in over],
                            line=dict(color="white", width=2)),
                customdata=[w for w, _ in games], hovertemplate="%{customdata}: %{x:.0f}<extra></extra>"))
        fig.add_vline(x=line, line=dict(color="#1b1b1b", dash="dash", width=2),
                      annotation_text=f"Line {line:g}", annotation_position="top")
        fig.update_layout(title=f"{STAT_LABELS.get(stat, stat)}: the line against the model's range and recent games",
                          showlegend=False, yaxis=dict(tickvals=[0, 1], ticktext=["Last 5 games", "Model range"],
                                                       range=[-0.35, 1.45], showgrid=False, zeroline=False),
                          xaxis_title=STAT_LABELS.get(stat, stat))
        xs = [line, r["model_proj"]] + (q or []) + [v for _, v in games]
        pad = 0.06 * max(max(xs), 1)
        fig.update_xaxes(range=[min(0, min(xs)) - pad, max(xs) + pad])
        st.plotly_chart(fig, width="stretch")
        st.caption("Bars: where the model expects the result to land (light: 80% of outcomes, dark: the middle half), "
                   "from its own past misses at this projection. Dots: his last 5 games, green when over the line. "
                   "Dashed line: the book's line.")
    with right:
        st.markdown("**Where the edge comes from**")
        side_word = "over" if side == "Over" else "under"
        bits = [
            f"**The market:** the other books at this line give the {side_word} a **{r['market_p']:.0%}** fair "
            f"chance (vig removed). {r['book']} prices it at {_price(r['price'])}, which needs "
            f"{breakeven(r['price']):.0%} to break even.",
            f"**The model:** it projects **{r['model_proj']:.1f}** {label}. In past games where it projected about "
            f"that much, the result finished {side_word} {line:g} about **{r['model_p']:.0%}** of the time"
            + (f" (after taking out its average lean on {label} this week, {r['lean_adj'] * 100:+.0f} pts on the over)"
               if abs(r.get("lean_adj") or 0) >= 0.005 else "") + ".",
            f"**Our chance:** {r['market_p']:.0%} + {r['k']:.2f} × ({r['model_p']:.0%} − {r['market_p']:.0%}) = "
            f"**{r['p']:.0%}**, against {breakeven(r['price']):.0%} to break even: "
            f"**{(r['p'] - breakeven(r['price'])) * 100:+.1f} pts**. "
            + ("Not trustworthy here: the model and the market are too far apart, so the model is probably missing "
               "news." if news else ""),
        ]
        if games:
            bits.append(f"**Recent games:** {_hits(games, side, line)} of his last {len(games)} finished {side_word} "
                        f"{line:g} ({', '.join(f'{v:.0f}' for _, v in games)}).")
        if log_row:
            ctx = []
            if log_row.get("dvp_fp_rank") is not None:
                ctx.append(f"{matchup_label(log_row['dvp_fp_rank'])} matchup vs {log_row['opponent']}")
            if log_row.get("implied_total") is not None:
                ctx.append(f"team implied for {log_row['implied_total']:.1f} pts")
            if log_row.get("injury_status"):
                ctx.append(f"listed {log_row['injury_status']}")
            drivers = sorted(((g, log_row.get(f"why_{g}")) for g in WHY_GROUPS
                              if g not in ("Recent form", "Role & usage") and log_row.get(f"why_{g}") is not None),
                             key=lambda x: abs(x[1]), reverse=True)[:3]
            vstat = VOLUME.get(r["fantasy_pos"], (None, "volume"))[1].lower()
            if drivers:
                ctx.append(f"biggest context effects on his {vstat}: "
                           + ", ".join(f"{g.lower()} {v:+.0%}" for g, v in drivers))
            if ctx:
                bits.append("**Context:** " + "; ".join(ctx) + ".")
        st.markdown("\n".join(f"- {b}" for b in bits))
        if r["other_books"]:
            st.caption(f"Other book: {r['other_books']}.")


@st.cache_data(ttl=600)
def load_ledger() -> pl.DataFrame | None:
    from src.predict import ledger
    return ledger.load()


def money(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}${abs(v):,.0f}"


def strong_banner(led: pl.DataFrame | None) -> None:
    """One line with the Strong picks' settled record, profit and ROI to date, above the filters."""
    from src.predict import ledger
    if led is None or led.filter(pl.col("tier") == "Strong").is_empty():
        st.caption("**Strong picks:** nothing recorded yet. `make score` records each week's Strong picks as $100 "
                   "bets at the best price and tracks profit and ROI as they settle (Track record at the bottom).")
        return
    t = ledger.running(led, "Strong").row(-1, named=True)
    pend = f", {t['cum_pending']} pending" if t["cum_pending"] else ""
    roi = f" (ROI {t['cum_roi']:+.1%})" if t["cum_roi"] is not None else ""
    st.markdown(
        f"**Strong picks, $100 each:** {t['cum_wins']}-{t['cum_losses']}-{t['cum_pushes']}{pend} · "
        f"profit {money(t['cum_profit'])} on ${t['cum_staked']:,.0f} settled{roi}. Details in Track record below.")


OUTCOME = {"won": "✅ Won", "lost": "❌ Lost", "push": "Push", "pending": "⏳ Pending", "void": "Void (DNP)"}


def track_record(led: pl.DataFrame | None) -> None:
    """Strong picks as $100 single bets at the best price: settled record, profit and ROI."""
    from src.predict import ledger
    st.subheader("Track record: Strong picks, $100 a bet")
    sp = None if led is None else ledger.strong_picks(led)
    if sp is None or sp.is_empty():
        st.info("No Strong picks recorded yet. `make score` records each week's Strong picks as single $100 bets at "
                "the best price and grades them as the games finish. A pick locks at kickoff, so this is the "
                "honest long-run test.")
        return
    run = ledger.running(led, "Strong")
    t = run.row(-1, named=True)
    k = st.columns(5)
    k[0].metric("Record", f"{t['cum_wins']}-{t['cum_losses']}-{t['cum_pushes']}",
                help=f"Wins-losses-pushes. {t['cum_pending']} pending." if t["cum_pending"] else "Wins-losses-pushes")
    decided = t["cum_wins"] + t["cum_losses"]
    k[1].metric("Win rate", f"{t['cum_wins'] / decided:.1%}" if decided else "—",
                help="Pushes left out. About 52.4% breaks even at −110.")
    k[2].metric("Staked", f"${t['cum_staked']:,.0f}", help="$100 on every settled bet. Pending and void bets aren't counted.")
    k[3].metric("Profit", money(t["cum_profit"]))
    k[4].metric("ROI", f"{t['cum_roi']:+.1%}" if t["cum_roi"] is not None else "—", help="Profit ÷ amount staked")
    if run.filter(pl.col("staked") > 0).height >= 2:  # a line needs two weeks of settled bets
        labels = [f"{s} wk{w}" for s, w in run.select("season", "week").iter_rows()]
        fig = go.Figure(go.Scatter(x=labels, y=run["cum_profit"], mode="lines+markers", name="Profit",
                                   line=dict(color=SERIES[0]), customdata=run["cum_roi"],
                                   hovertemplate="%{x}: %{y:+$,.0f} (ROI %{customdata:+.1%})<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
        fig.update_layout(title="Running profit, settled Strong bets", yaxis_title="Profit ($)",
                          yaxis_tickformat="$,.0f", showlegend=False)
        st.plotly_chart(style(fig, 300), width="stretch")
    st.markdown("**By week**")
    st.dataframe(pl.DataFrame([{
        "Week": f"{r['season']} wk{r['week']}", "Bets": r["picks"],
        "W-L-Push": f"{r['wins']}-{r['losses']}-{r['pushes']}", "Pending": r["pending"],
        "Staked": f"${r['staked']:,.0f}", "Profit": money(r["profit"]),
        "ROI": f"{r['roi']:+.1%}" if r["roi"] is not None else "—",
        "Lifetime profit": money(r["cum_profit"]),
        "Lifetime ROI": f"{r['cum_roi']:+.1%}" if r["cum_roi"] is not None else "—"}
        for r in run.reverse().iter_rows(named=True)]).to_pandas(), hide_index=True, width="stretch")
    weeks = sp.select("season", "week").unique(maintain_order=True).rows()
    pick = st.selectbox("Bets for week", weeks, format_func=lambda x: f"{x[0]} week {x[1]}", key="tr_week")
    g = sp.filter((pl.col("season") == pick[0]) & (pl.col("week") == pick[1]))
    st.dataframe(pl.DataFrame([{
        "Player": f"{r['player_name']} ({r['team']})",
        "Bet": f"{r['side']} {r['line']:g} {STAT_SHORT.get(r['stat'], r['stat'])}",
        "Best price": f"{r['book']} {_price(r['price'])}", "To win": money(r["to_win"]),
        "Result": f"{r['actual']:g}" if r["actual"] is not None else "—",
        "Outcome": OUTCOME.get(r["status"], r["status"]),
        "Profit": money(r["profit"]) if r["profit"] is not None else "—"} for r in g.iter_rows(named=True)],
        schema=["Player", "Bet", "Best price", "To win", "Result", "Outcome", "Profit"]).to_pandas(),
        hide_index=True, width="stretch")


def model_check(led: pl.DataFrame | None) -> None:
    """Calibration and closing line value over every recorded pick (report only)."""
    from src.eval import market
    if led is None or led.is_empty():
        return
    st.subheader("Model check: is the edge real?")
    st.caption("Uses every settled bet in every tier, since Strong alone takes most of a season to say anything. "
               "Nothing here changes the picks. Full tables in `reports/model_check.md`.")
    left, right = st.columns([3, 2])
    with left:
        cm, cb = (market.calibration(led, c) for c in ("model_p", "book_p"))
        cm, cb = (d.filter(pl.col("bets") >= 3) if d.height else d for d in (cm, cb))  # tiny groups mislead
        if cm.is_empty():
            st.info("Calibration appears once bets settle.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0.3, 0.85], y=[0.3, 0.85], mode="lines", name="Perfectly calibrated",
                                     line=dict(color=NEUTRAL, dash="dot", width=1), hoverinfo="skip"))
            for name, d, col, color in (("Model", cm, "model_says", SERIES[0]), ("Books", cb, "book_says", SERIES[1])):
                fig.add_trace(go.Scatter(
                    x=d[col], y=d["won"], mode="lines+markers", name=name, line=dict(color=color),
                    marker=dict(size=10), error_y=dict(type="data", array=d["won_se"], thickness=1, color=color),
                    customdata=d.select("bets", "bin").rows(),
                    hovertemplate=f"{name} said %{{x:.0%}} (%{{customdata[1]}}), won %{{y:.0%}}"
                                  "<br>%{customdata[0]} bets<extra></extra>"))
            fig.update_layout(title="Predicted chance vs how often bets won", xaxis_title="Predicted chance to win",
                              yaxis_title="Actually won", xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                              legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(style(fig, 360), width="stretch")
            b = market.brier(led)
            better = "model's" if b["loss_model"] < b["loss_book"] else "books'"
            st.caption(f"Points under the dotted line: bets won less often than predicted. Bars are ±1 standard "
                       f"error; groups under 3 bets left out. Over {b['bets']} settled bets the {better} chances fit better (log loss model "
                       f"{b['loss_model']:.3f}, books {b['loss_book']:.3f}; lower is better).")
    with right:
        st.markdown("**Closing line value**")
        c = market.clv_summary(led)
        if c.is_empty() or not c["moved"].item():
            st.info("Needs two `make lines` pulls in a week, e.g. one midweek and one a few hours before kickoff. "
                    "It checks whether the line moved toward each pick between them: lines that keep moving your way "
                    "show a real edge long before wins and losses can.")
        else:
            r = c.row(0, named=True)
            s = market.clv_summary(led.filter(pl.col("tier") == "Strong"))
            sr = s.row(0, named=True) if s.height else None
            k = st.columns(2)
            k[0].metric("Beat the close, all picks", pct_or_dash(r["beat_close_rate"]),
                        help=f"{r['toward_pick']} of {r['moved']} picks whose line or price moved. Above 50% over "
                             "many weeks means the model sees moves before the market makes them.")
            k[1].metric("Beat the close, Strong", pct_or_dash(sr["beat_close_rate"]) if sr else "—",
                        help=f"{sr['toward_pick']} of {sr['moved']}" if sr else None)
            st.caption(f"Average line move toward the pick: {r['avg_line_move']:+.2f} points over "
                       f"{r['tracked']} picks seen in two or more pulls.")
        fit = market.fit_blend(led)
        st.markdown("**Model vs book weighting**")
        n = market.settled(led).height
        if fit is None:
            st.caption(f"Fitted once there are {market.MIN_FIT} settled bets ({n} so far): it learns how much "
                       "weight the model's chances deserve next to the market's.")
        else:
            share = f"{fit['model_share']:.0%}" if fit["model_share"] is not None else "unclear"
            st.metric("Model's share of the weight", share,
                      help="From a logistic fit of results on the model's and the books' chances (in-sample). "
                           "Well below 50%: the model's chances should be pulled toward the market's.")


def pct_or_dash(v: float | None) -> str:
    return "—" if v is None else f"{v:.0%}"


def regression_chart(p: pl.DataFrame, stat_choice: str) -> None:
    """Model projection vs the book's line for one stat, with a least-squares fit."""
    import numpy as np
    st.subheader("Model projection vs sportsbook line")
    stats = [s for s in STAT_LABELS if s in set(p["stat"])]
    if not stats:
        return
    if stat_choice in stats:
        s = stat_choice
    else:
        default = "receiving_yards" if "receiving_yards" in stats else stats[0]
        s = st.columns(3)[0].selectbox("Stat", stats, index=stats.index(default),
                                       format_func=lambda x: STAT_LABELS.get(x, x), key="ln_reg_stat")
    d = p.filter(pl.col("stat") == s)
    if d.height < 3:
        st.caption("Too few props for a fit with these filters.")
        return
    x, y = d["line"].to_numpy(), d["model_proj"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2) if np.std(x) > 0 and np.std(y) > 0 else float("nan")
    fig = px.scatter(d.to_pandas(), x="line", y="model_proj", color="fantasy_pos", hover_name="player_name",
                     hover_data={"book": True, "side": True, "tier": True, "fantasy_pos": False},
                     color_discrete_map=POS_COLORS, category_orders={"fantasy_pos": POSITIONS},
                     labels={"line": "Sportsbook line", "model_proj": "Model projection", "fantasy_pos": "Position",
                             "side": "Pick", "tier": "Tier"})
    fig = style(fig, 440)
    hi = float(max(x.max(), y.max())) * 1.05
    xs = np.array([0, hi])
    fig.add_trace(go.Scatter(x=xs, y=intercept + slope * xs, mode="lines", name="Fit",
                             line=dict(color="#1b1b1b", width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=xs, mode="lines", name="Model = line",
                             line=dict(color=NEUTRAL, width=1, dash="dot"), hoverinfo="skip"))
    fig.update_layout(title=f"{STAT_LABELS.get(s, s)}: model = {intercept:.1f} + {slope:.2f} × line "
                            f"(R² {r2:.2f}, {d.height} props)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Each dot is one prop (the line shown in the table). Black line: least-squares fit of the model's "
               "projection on the line. Dotted: where the model would equal the line. A slope below 1 means the model "
               "is more conservative than the books on big lines (and more generous on small ones); points far from "
               "the fit are where the two disagree most. R² is how much of the model's projections the lines explain.")


def tab_lines() -> None:
    from src.eval.market import learned_k
    from src.predict.lines import LEAN_EV, NEWS_GAP, STRONG_EV, picks
    stems = week_logs()
    if not stems:
        st.info("No projection logs yet. Run `make predict`.")
        return
    top = st.columns([1, 3])
    stem = top[0].selectbox("Week", stems, format_func=week_label, key="ln_week")
    lines = load_lines(stem)
    if lines is None:
        st.info(
            "No sportsbook props archived for this week yet. To compare with DraftKings and FanDuel:\n\n"
            "1. Get a free API key at https://the-odds-api.com (500 credits a month; a full week costs about 112).\n"
            "2. Run `make lines` in a terminal before the games. It asks for the key once and keeps it until it "
            "runs out of credits (or set `ODDS_API_KEY`).\n"
            "3. Re-run `make lines` closer to kickoff for sharper lines, then refresh this page.\n\n"
            "Lines are stored locally in `data/raw/odds_props/` and aren't committed to the repo.")
        return
    led = load_ledger()
    kinfo = learned_k(led)
    nb = lines["book"].n_unique()
    top[1].caption(
        f"Player props from {nb} books and exchanges (latest pull before each game), valued against the market "
        f"consensus and the context model. **Green rows** are bets worth at least ${LEAN_EV:g} (Lean) or "
        f"${STRONG_EV:g} (Strong) per $100 at the best price. **Amber rows** are disagreements too big to trust: "
        f"check the news. Click a row to see where its edge comes from.")
    strong_banner(led)
    with st.expander("How the edge is calculated"):
        k_note = (f"learned from {kinfo['bets']:,} settled bets (best fit {kinfo['k_fit']:.2f}, pulled toward "
                  f"{kinfo['prior']:.2f} so one odd week can't swing it)" if kinfo["bets"] else "a starting value until bets settle")
        st.markdown(
            "1. **Market chance.** Each book's over and under prices, converted to probabilities, add up to more "
            "than 100%; the extra is the book's cut (the vig). Scaled to 100%, that's the book's fair chance. The "
            "**market chance** for a price is the average fair chance of the *other* books at the same line, so a "
            "book that's out of line with the rest stands out.\n"
            "2. **Model chance.** The context model projects the stat; its backtest misses at that projection level "
            "give the chance of finishing over or under the line, after taking out its slate-wide lean.\n"
            f"3. **Our chance** = market chance + **K** × (model chance − market chance), with **K = {kinfo['k']:.2f}**, "
            f"{k_note}. K is how much of the model's disagreement to believe. Every settled bet updates it: when the "
            "model's big disagreements lose, K falls. On week 14, believing the model fully did worse than the "
            "market alone; a quarter of its disagreement did best.\n"
            "4. **Edge** = our chance − the price's break-even chance (vig included), at the best price across all "
            "books. Strong and Lean are bets worth at least "
            f"${STRONG_EV:g} and ${LEAN_EV:g} per $100. A price can have an edge with no model opinion at all, when "
            "it beats the other books' consensus: that's line shopping.\n"
            f"5. **Check news.** Model and market more than {NEWS_GAP * 100:.0f} pts apart, the model at 80%+, or a "
            "line far from the projection on a volume or yardage stat: the market almost always knows something "
            "(a role change, an injury). On week 14 these lost badly, so they're flagged instead of bet.\n\n"
            "**Caveats:** the dollar cut-offs are judgment calls, and K has one week of results behind it. Books are "
            "hard to beat, so treat this as research, not betting advice. The Track record below is the honest test.")

    f1 = st.columns(3)
    f2 = st.columns(3)
    teams = sorted(set(lines["team"].drop_nulls()))
    team = f1[0].selectbox("Team", ["All teams"] + teams, key="ln_team")
    pos = f1[1].selectbox("Position", ["All positions"] + POSITIONS, key="ln_pos")
    pool = lines
    if team != "All teams":
        pool = pool.filter(pl.col("team") == team)
    if pos != "All positions":
        pool = pool.filter(pl.col("fantasy_pos") == pos)
    players = sorted(set(pool["player_name"].drop_nulls()))
    player = f1[2].selectbox("Player", ["All players"] + players, key="ln_player")
    stats = [s for s in STAT_LABELS if s in set(pool["stat"])]
    stat = f2[0].selectbox("Stat", ["All stats"] + stats, key="ln_stat",
                           format_func=lambda s: STAT_LABELS.get(s, s))
    books = sorted(set(lines["book"]))
    book = f2[1].selectbox("Book", ["Best price"] + books, key="ln_book",
                           help="Best price: for each prop, the book or exchange with the most valuable line and "
                                "price for the side we favor")
    show = f2[2].selectbox("Show", list(SHOW), key="ln_show")

    if book != "Best price":
        pool = pool.filter(pl.col("book") == book)
    # The lean adjustment is computed over the whole slate (per stat), before team/player filters.
    allp = picks(lines if book == "Best price" else lines.filter(pl.col("book") == book), kinfo["k"])
    p = allp.join(pool.select("player_id", "stat").unique(), on=["player_id", "stat"], how="semi")
    if player != "All players":
        p = p.filter(pl.col("player_name") == player)
    if stat != "All stats":
        p = p.filter(pl.col("stat") == stat)
    counts = dict(p["tier"].value_counts().iter_rows()) if p.height else {}
    if SHOW[show]:
        p = p.filter(pl.col("tier").is_in(SHOW[show]))

    k = st.columns(4)
    k[0].metric("Props", f"{sum(counts.values()):,}")
    k[1].metric("●● Strong", counts.get("Strong", 0), help=f"Worth ≥ ${STRONG_EV:g} per $100 at the best price")
    k[2].metric("● Lean", counts.get("Lean", 0), help=f"Worth ≥ ${LEAN_EV:g} per $100 at the best price")
    k[3].metric("⚠ Check news", counts.get("Check news", 0), help="Model and market too far apart to trust: check the news")

    if p.is_empty():
        st.info("No props match these filters.")
        st.divider()
        track_record(led)
        model_check(led)
        return
    if player == "All players":
        pick_cards(p)

    recent = load_context(stem, "recent")
    table = pick_table(p, recent)
    event = st.dataframe(style_picks(table), hide_index=True, width="stretch", column_config=PICK_COLS,
                         height=min(38 + 35 * table.height, 520), on_select="rerun", selection_mode="single-row",
                         key=f"ln_table_{stem}_{team}_{pos}_{player}_{stat}_{book}_{show}")
    rows = event.selection.rows if event is not None else []
    i = rows[0] if rows else 0
    if not rows:
        st.caption("Showing the top row. Click any row to see its breakdown.")
    r = p.row(i, named=True)
    log = load_week(stem)
    lr = log.filter((pl.col("model") == CHALLENGER) & (pl.col("player_id") == r["player_id"]))
    st.divider()
    gaps = allp.filter((pl.col("player_id") == r["player_id"]) & pl.col("role_gap")).to_dicts()
    prop_detail(r, lr.row(0, named=True) if lr.height else None, recent, load_report("residuals_half_ppr"), gaps)
    st.divider()
    regression_chart(p, stat)
    st.divider()
    track_record(led)
    model_check(led)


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
