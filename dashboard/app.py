"""Interactive dashboard for the projection log and the backtest.

    streamlit run dashboard/app.py

Reads only committed files (predictions/, reports/data/), so it works from a fresh clone.
The Player explorer tab also uses the full backtest predictions in data/processed/ when they exist locally.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import plotly.express as px  # noqa: E402
import polars as pl  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import PRIMARY_MODEL  # noqa: E402
from src.eval.metrics import RELEVANT_STATS, position_week_metrics, summarize  # noqa: E402
from src.scoring import FORMATS, PROJECTED_STATS  # noqa: E402

PREDICTIONS = ROOT / "predictions"
REPORT_DATA = ROOT / "reports" / "data"
BACKTEST_PREDS = ROOT / "data" / "processed" / "backtest" / "predictions_half_ppr.parquet"

POSITIONS = ["QB", "RB", "WR", "TE"]
FORMAT_LABELS = {"half_ppr": "Half-PPR", "ppr": "PPR", "std": "Standard"}
METRIC_LABELS = {"mae": "MAE (fantasy pts, lower is better)", "spearman": "Spearman rank corr (higher is better)",
                 "top_n_hit": "Top-N hit rate (higher is better)"}
METRIC_SHORT = {"mae": "MAE", "spearman": "Spearman rank correlation", "top_n_hit": "Top-N hit rate"}

# Fixed categorical order: a model keeps its color everywhere, whatever is filtered.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_ORDER = ["avg_ewm", "avg_shrunk", "avg_season", "avg_last5", "avg_last3"]
POS_COLORS = {"QB": SERIES[0], "RB": SERIES[1], "WR": SERIES[2], "TE": SERIES[3]}


def model_colors(models) -> dict[str, str]:
    known = MODEL_ORDER + sorted(set(models) - set(MODEL_ORDER))
    return {m: SERIES[i % len(SERIES)] for i, m in enumerate(known)}


def style(fig, height: int = 380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="",
                      hovermode="closest")
    fig.update_traces(selector=dict(type="scatter"), line_width=2, marker_size=8)
    fig.update_xaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------- data loading
@st.cache_data
def week_logs() -> list[str]:
    return sorted((p.stem for p in PREDICTIONS.glob("*_wk*.parquet")), reverse=True)


@st.cache_data
def load_week(stem: str) -> pl.DataFrame:
    return pl.read_parquet(PREDICTIONS / f"{stem}.parquet")


@st.cache_data
def load_backtest() -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    pw, se = REPORT_DATA / "backtest_position_week_half_ppr.parquet", REPORT_DATA / "backtest_stat_errors_half_ppr.parquet"
    return (pl.read_parquet(pw) if pw.exists() else None, pl.read_parquet(se) if se.exists() else None)


@st.cache_data
def load_scored() -> pl.DataFrame | None:
    files = sorted((PREDICTIONS / "scored").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed") if files else None


@st.cache_data
def load_backtest_preds() -> pl.DataFrame | None:
    return pl.read_parquet(BACKTEST_PREDS) if BACKTEST_PREDS.exists() else None


# ---------------------------------------------------------------- tabs
def tab_projections() -> None:
    stems = week_logs()
    if not stems:
        st.info("No projection logs yet. Run `make predict` to create one in predictions/.")
        return
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    stem = c1.selectbox("Week", stems, format_func=lambda s: s.replace("_wk", " · week ").lstrip("0"))
    df_all = load_week(stem)
    models = sorted(df_all["model"].unique())
    model = c2.selectbox("Model", models, index=models.index(PRIMARY_MODEL) if PRIMARY_MODEL in models else 0)
    fmt = c3.selectbox("Scoring", FORMATS, index=FORMATS.index("half_ppr"), format_func=FORMAT_LABELS.get)
    positions = c4.multiselect("Positions", POSITIONS, default=POSITIONS)

    c5, c6, c7 = st.columns([2, 1, 1])
    teams = sorted(df_all["team"].drop_nulls().unique())
    team_sel = c5.multiselect("Teams", teams, placeholder="All teams")
    search = c6.text_input("Player search", placeholder="e.g. Gibbs")
    top_n = c7.slider("Show top", 10, 60, 25, step=5)

    fp = f"fp_{fmt}"
    df = df_all.filter((pl.col("model") == model) & pl.col("fantasy_pos").is_in(positions))
    if team_sel:
        df = df.filter(pl.col("team").is_in(team_sel))
    if search:
        df = df.filter(pl.col("player_name").str.to_lowercase().str.contains(search.lower(), literal=True))
    df = df.sort(fp, descending=True)

    logged = df_all["logged_at"].max()
    pre = df_all["pre_kickoff"].mean()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Players projected", f"{df_all.filter(pl.col('model') == model).height:,}")
    k2.metric("Logged at (UTC)", f"{logged:%a %b %d %H:%M}" if logged else "n/a")
    k3.metric("Logged before kickoff", f"{pre:.0%}")
    k4.metric("Code version", df_all["code_version"][0])

    if df.height == 0:
        st.warning("No players match these filters.")
        return
    top = df.head(top_n).with_columns(
        (pl.col("player_name") + " (" + pl.col("team") + ")").alias("label"),
        pl.col("injury_status").fill_null("—"),
    )
    fig = px.bar(
        top.to_pandas(), x=fp, y="label", color="fantasy_pos", orientation="h",
        color_discrete_map=POS_COLORS, category_orders={"label": top["label"].to_list(), "fantasy_pos": POSITIONS},
        hover_data={"opponent": True, "injury_status": True, "implied_total": ":.1f", fp: ":.1f", "label": False},
        labels={fp: f"Projected {FORMAT_LABELS[fmt]} points", "label": "", "fantasy_pos": "Position"},
        title=f"Top {min(top_n, df.height)} projected players, {FORMAT_LABELS[fmt]} ({model})",
    )
    fig.update_traces(marker_line_width=0)
    st.plotly_chart(style(fig, height=max(360, 22 * top.height + 80)), width="stretch")

    st.subheader("Projected stat lines")
    cols = ["player_name", "fantasy_pos", "team", "opponent", "injury_status", fp, "implied_total",
            "snap_share_l3", "target_share_l3"] + [s for g in ("passing", "rushing", "receiving") for s in PROJECTED_STATS[g]]
    st.dataframe(
        df.select(cols).with_columns(pl.col("injury_status").fill_null("")).to_pandas(),
        hide_index=True, width="stretch",
        column_config={
            fp: st.column_config.NumberColumn("Proj pts", format="%.1f"),
            "player_name": "Player", "fantasy_pos": "Pos", "team": "Team", "opponent": "Opp",
            "injury_status": "Injury",
            "snap_share_l3": st.column_config.NumberColumn("Snap % (L3)", format="percent"),
            "target_share_l3": st.column_config.NumberColumn("Tgt % (L3)", format="percent"),
            "implied_total": st.column_config.NumberColumn("Team implied pts", format="%.1f"),
            **{s: st.column_config.NumberColumn(s.replace("_", " ").capitalize(), format="%.1f")
               for g in ("passing", "rushing", "receiving") for s in PROJECTED_STATS[g]},
        },
    )
    st.download_button("Download as CSV", df.select(cols).write_csv(), f"{stem}_{model}_{fmt}.csv", "text/csv")


def tab_backtest() -> None:
    pw, se = load_backtest()
    if pw is None:
        st.info("No backtest summary found. Run `make backtest` to create reports/data/.")
        return
    colors = model_colors(pw["model"].unique())
    st.caption("Walk-forward backtest, half-PPR. Each target week is predicted using only earlier data. "
               "Metrics are computed within each position-week, then averaged.")

    overall = summarize(pw).sort("mae")
    best = overall.row(0, named=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best model (by MAE)", best["model"])
    k2.metric("MAE", f"{best['mae']:.2f} pts")
    k3.metric("Spearman", f"{best['spearman']:.3f}")
    k4.metric("Top-N hit rate", f"{best['top_n_hit']:.1%}")

    c1, c2 = st.columns([1, 2])
    metric = c1.selectbox("Metric", list(METRIC_LABELS), format_func=METRIC_LABELS.get)
    models = c2.multiselect("Models", list(colors)[: len(overall)], default=overall["model"].to_list())
    sub = pw.filter(pl.col("model").is_in(models))
    if sub.height == 0:
        st.warning("Pick at least one model.")
        return

    left, right = st.columns(2)
    by_season = summarize(sub, ["season"]).to_pandas()
    fig = px.line(by_season, x="season", y=metric, color="model", markers=True, color_discrete_map=colors,
                  labels={metric: METRIC_LABELS[metric], "season": "Season"}, title=f"{METRIC_SHORT[metric]} by season")
    fig.update_xaxes(dtick=1)
    left.plotly_chart(style(fig), width="stretch")

    by_pos = summarize(sub, ["fantasy_pos"]).to_pandas()
    fig = px.bar(by_pos, x="fantasy_pos", y=metric, color="model", barmode="group", color_discrete_map=colors,
                 category_orders={"fantasy_pos": POSITIONS},
                 labels={metric: METRIC_LABELS[metric], "fantasy_pos": "Position"}, title=f"{METRIC_SHORT[metric]} by position")
    fig.update_traces(marker_line_width=2, marker_line_color="rgba(0,0,0,0)")
    right.plotly_chart(style(fig), width="stretch")

    st.subheader("Week by week")
    c1, c2 = st.columns([1, 1])
    pos = c1.selectbox("Position", ["All"] + POSITIONS)
    window = c2.slider("Rolling window (weeks)", 1, 17, 8)
    ww = sub if pos == "All" else sub.filter(pl.col("fantasy_pos") == pos)
    weekly = (summarize(ww, ["season", "week"]).sort("model", "season", "week")
              .with_columns(pl.col(metric).rolling_mean(window, min_samples=1).over("model").alias("rolling"),
                            (pl.col("season").cast(str) + " wk" + pl.col("week").cast(str)).alias("week_label")))
    fig = px.line(weekly.to_pandas(), x="week_label", y="rolling", color="model", color_discrete_map=colors,
                  hover_data={"week_label": True, metric: ":.3f", "rolling": ":.3f"},
                  labels={"rolling": f"{METRIC_SHORT[metric]}, {window}-week rolling mean", "week_label": ""},
                  title=f"{METRIC_SHORT[metric]} over time, {pos if pos != 'All' else 'all positions'}")
    fig.update_xaxes(nticks=16)
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig, 420), width="stretch")

    if se is not None:
        st.subheader("Per-stat error")
        c1, c2 = st.columns([1, 1])
        m = c1.selectbox("Model ", overall["model"].to_list())
        kind = c2.radio("Show", ["bias", "mae"], horizontal=True,
                        format_func={"bias": "Bias (projected − actual)", "mae": "MAE"}.get)
        s = se.filter(pl.col("model") == m)
        stats = list(dict.fromkeys(x for p in POSITIONS for x in RELEVANT_STATS[p]))
        grid = s.pivot(on="stat", index="fantasy_pos", values=kind).to_pandas().set_index("fantasy_pos")
        grid = grid.reindex(index=POSITIONS, columns=[c for c in stats if c in grid.columns])
        if kind == "bias":
            # Raw bias isn't comparable across stats (yards vs TDs), so color by bias / actual mean.
            means = s.pivot(on="stat", index="fantasy_pos", values="actual_mean").to_pandas().set_index("fantasy_pos")
            rel = (grid / means.reindex_like(grid)).astype(float)
            lim = float(max(0.05, min(0.5, rel.abs().max().max())))
            text = grid.map(lambda v: "" if v != v else f"{v:+.2f}").values
            fig = px.imshow(rel, color_continuous_scale=["#1757ac", "#84b9f3", "#efefef", "#f48b8c", "#b62526"],
                            zmin=-lim, zmax=lim, aspect="auto", labels=dict(color="bias / actual mean"),
                            title=f"Bias relative to the actual mean, {m} (red = over-projects, blue = under)")
            fig.update_traces(text=text, texttemplate="%{text}",
                              hovertemplate="%{y} %{x}<br>bias %{text}<br>relative %{z:.1%}<extra></extra>")
        else:
            fig = px.imshow(grid.astype(float), color_continuous_scale=["#cce3fd", "#519ced", "#0e3d7e"],
                            aspect="auto", labels=dict(color="MAE"),
                            title=f"Per-stat MAE (per player-game), {m}")
            fig.update_traces(text=grid.map(lambda v: "" if v != v else f"{v:.2f}").values, texttemplate="%{text}")
        fig.update_xaxes(title="", tickangle=-30)
        fig.update_yaxes(title="")
        st.plotly_chart(style(fig, 320), width="stretch")
        with st.expander("Table view"):
            st.dataframe(s.to_pandas(), hide_index=True, width="stretch")

    with st.expander("Overall summary table"):
        st.dataframe(overall.to_pandas(), hide_index=True, width="stretch")


def tab_live() -> None:
    rows = load_scored()
    if rows is None:
        st.info("No weeks have been scored yet. After a logged week's games are played, run `make score`; "
                "graded weeks appear here (from predictions/scored/).")
        return
    colors = model_colors(rows["model"].unique())
    played = rows.filter(~pl.col("did_not_play"))
    pw = position_week_metrics(played)
    overall = summarize(pw).sort("mae")
    st.caption("Projections logged before kickoff, graded against what happened. Players who were projected "
               "but didn't play are left out of the metrics and counted on the right.")
    left, right = st.columns([2, 1])
    left.dataframe(overall.to_pandas(), hide_index=True, width="stretch")
    dnp = rows.group_by("model").agg(pl.col("did_not_play").sum().alias("projected but did not play")).sort("model")
    right.dataframe(dnp.to_pandas(), hide_index=True, width="stretch")

    weekly = summarize(pw, ["season", "week"]).with_columns(
        (pl.col("season").cast(str) + " wk" + pl.col("week").cast(str)).alias("week_label")).sort("season", "week")
    fig = px.line(weekly.to_pandas(), x="week_label", y="mae", color="model", markers=True,
                  color_discrete_map=colors, labels={"mae": "MAE (fantasy pts)", "week_label": ""},
                  title="Live MAE by week")
    st.plotly_chart(style(fig), width="stretch")

    weeks = weekly["week_label"].unique(maintain_order=True).to_list()
    wk = st.selectbox("Projected vs actual for week", weeks[::-1])
    s, w = wk.split(" wk")
    pts = played.filter((pl.col("season") == int(s)) & (pl.col("week") == int(w)) & (pl.col("model") == PRIMARY_MODEL))
    if pts.height:
        fig = px.scatter(pts.to_pandas(), x="pred", y="actual", color="fantasy_pos", color_discrete_map=POS_COLORS,
                         hover_name="player_name", category_orders={"fantasy_pos": POSITIONS},
                         labels={"pred": "Projected pts", "actual": "Actual pts", "fantasy_pos": "Position"},
                         title=f"Projected vs actual, {wk} ({PRIMARY_MODEL})")
        hi = float(max(pts["pred"].max(), pts["actual"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=hi, y1=hi, line=dict(color="gray", dash="dot", width=1))
        st.plotly_chart(style(fig, 460), width="stretch")


def tab_player() -> None:
    preds = load_backtest_preds()
    if preds is None:
        st.info("This tab uses the full backtest predictions, which aren't committed (they're about 8 MB). "
                "Build them locally with `make backfill` then `make backtest`.")
        return
    players = (preds.filter(pl.col("model") == PRIMARY_MODEL).group_by("player_id")
               .agg(pl.col("player_name").last(), pl.col("fantasy_pos").last(), pl.col("team").last(),
                    pl.col("actual").sum().alias("total")).sort("total", descending=True))
    labels = {r["player_id"]: f"{r['player_name']} ({r['fantasy_pos']}, {r['team']})" for r in players.iter_rows(named=True)}
    c1, c2 = st.columns([2, 1])
    pid = c1.selectbox("Player (sorted by total fantasy points since 2019)", list(labels), format_func=labels.get)
    seasons = sorted(preds["season"].unique())
    season = c2.selectbox("Season", ["All"] + seasons[::-1])
    p = preds.filter((pl.col("player_id") == pid) & (pl.col("model") == PRIMARY_MODEL))
    if season != "All":
        p = p.filter(pl.col("season") == season)
    p = p.sort("season", "week").with_columns(
        (pl.col("season").cast(str) + " wk" + pl.col("week").cast(str)).alias("game"))
    if p.height == 0:
        st.warning("No games for that selection.")
        return
    k1, k2, k3 = st.columns(3)
    k1.metric("Games", p.height)
    k2.metric("Avg actual pts", f"{p['actual'].mean():.1f}")
    k3.metric("Avg abs error", f"{(p['pred'] - p['actual']).abs().mean():.1f}")
    long = p.unpivot(index=["game", "opponent"], on=["actual", "pred"], variable_name="series", value_name="points")
    long = long.with_columns(pl.col("series").replace({"actual": "Actual", "pred": f"Projected ({PRIMARY_MODEL})"}))
    fig = px.line(long.to_pandas(), x="game", y="points", color="series", markers=True,
                  color_discrete_sequence=SERIES[:2], hover_data={"opponent": True},
                  labels={"points": "Half-PPR points", "game": ""}, title=f"{labels[pid]}: projected vs actual")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(nticks=20)
    st.plotly_chart(style(fig, 420), width="stretch")


# ---------------------------------------------------------------- page
st.set_page_config(page_title="NFL projections", page_icon="🏈", layout="wide")
st.title("NFL projections dashboard")
tabs = st.tabs(["Weekly projections", "Backtest", "Live scores", "Player explorer"])
with tabs[0]:
    tab_projections()
with tabs[1]:
    tab_backtest()
with tabs[2]:
    tab_live()
with tabs[3]:
    tab_player()
