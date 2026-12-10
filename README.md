# nfl-model

An internal NFL data warehouse and weekly projection system. It covers QB, RB, WR, and TE players and
team defenses, with data from 2018 to the current season. Each year's data is added to the same database.

## Goals

1. **One rebuildable database.** All data comes from [nflverse](https://github.com/nflverse) through
   `nflreadpy`. Nothing is edited by hand. Running the scripts rebuilds everything, and adding a season
   is one command.
2. **Project stat lines, not fantasy points.** Each player gets a projected line (attempts, yards, TDs,
   carries, targets, receptions, and so on). Fantasy points are always derived from that line with
   `src/scoring.py`. The default format is **half-PPR**; standard and PPR are also stored.
3. **Averages first, then context.** The baselines are averages of each stat (last-N, EWM, season,
   shrunk season). The context model (`gbm_context`, see below) adds matchup, trends, betting lines and
   teammate availability. It replaced the averages as the headline model only after beating them in a
   walk-forward backtest, including on held-out seasons.
4. **No leakage.** Every feature for week *W* uses only data from before week *W*. All feature code goes
   through one guard (`src/features/asof.py`), and tests check it.
5. **Honest evaluation.** Validation is walk-forward only. Models are scored with MAE, Spearman rank
   correlation within each position-week, top-N hit rate, and per-stat MAE and bias. Live projections
   are logged before kickoff and scored afterward.

## Quickstart: run the dashboard

The dashboard reads only files that are committed to this repo (the weekly projection logs in
`predictions/` and the backtest summaries in `reports/data/`), so it works right after cloning.
You don't need to download any NFL data first.

Requires Python 3.12.

```bash
git clone https://github.com/rjpark05/nfl-model.git
cd nfl-model

python3.12 -m venv .venv            # or: make setup
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run dashboard/app.py      # or: make dashboard
```

Streamlit opens the dashboard in your browser at <http://localhost:8501>. Stop it with `Ctrl+C`
in the terminal. If port 8501 is busy, add `--server.port 8502`.

| Tab | Shows | Needs |
|---|---|---|
| Fantasy rankings | The week's rankings by position (or FLEX): projected points with a floor-to-ceiling range, projected volume, last-5 volume trend, matchup, Vegas implied total and spread, injury status, and the FantasyPros expert rank. Players ruled Out are left out and listed separately. | `predictions/` (committed) |
| Player outlook | One player's projection for the week: stat line, floor and ceiling, matchup and game setting, teammates out, his last 5 games next to this week's projection, and a "why" chart of what moved his projected volume. Sportsbook props too, if archived. | `predictions/` (committed) |
| Sportsbook lines | DraftKings and FanDuel player props next to the model: line, no-vig probability of the over, model projection, model probability, edge. | `make lines` with an `ODDS_API_KEY` (local only) |
| Model evaluation | Context model vs the averages: holdout results with confidence intervals, by season and position, by situation, calibration, what drives the projections, per-stat bias. | `reports/data/` (committed) |
| Live results | How logged projections did once the games were played, rankings vs FantasyPros experts, and graded sportsbook lines. | `make score` |
| Player history | One player's projected vs. actual points, game by game, since 2019. | the full local backtest (`make backfill`, then `make backtest`) |

To see new results, refresh the browser tab after `make predict`, `make score`, or `make backtest`.
If a tab doesn't update, use **⋮ → Clear cache** in the dashboard menu.

## Weekly workflow

```bash
make score            # Tue/Wed: refresh data, grade last week's log -> reports/live_scores.md
make predict          # Thu before TNF: refresh data, log this week's projections -> predictions/
git add predictions && git commit -m "Week N projections"   # timestamps the log

make predict-refresh  # Sat/Sun, after the final injury report: re-project games that haven't started
make lines            # optional: archive DraftKings/FanDuel props for the comparison (needs ODDS_API_KEY)
git add predictions && git commit -m "Week N refresh"
```

`make predict-refresh` replaces only rows for games that haven't kicked off, so Thursday's projections for
the Thursday game stay exactly as first logged. The final injury designations (Out / Doubtful) come out
on Friday, so refreshing on the weekend is what removes players ruled out for Sunday.

Other commands: `make backfill` (first run, downloads 2018+ data, takes a while), `make update`, `make db`,
`make backtest`, `make test`, `make dashboard`, `make new-season SEASON=2027`.

## Sportsbook comparison (optional)

The Sportsbook lines tab compares the model with DraftKings and FanDuel player props: passing yards,
TDs and attempts; rushing yards and attempts; receptions and receiving yards. Props come from
[The Odds API](https://the-odds-api.com).

1. Get a free key there. The free plan has 500 credits a month; one full-week pull costs about 112.
2. `export ODDS_API_KEY=your-key` (add it to `~/.zshrc` to keep it). Never commit the key.
3. `make lines` before the games. Run it again closer to kickoff for sharper lines; the latest pull
   before each game is the one compared and graded.

Props are stored in `data/raw/odds_props/` and are not committed (check The Odds API's terms before
publishing their data). Historical props aren't on the free plan, so the comparison starts from your
first pull. `make score` grades it afterward: the line's error vs the model's error, and how often the
actual result landed on the side of the line the model leaned to (summary in `reports/live_props.md`).

## Pipeline

```
nflreadpy ─► data/raw/<source>/season=YYYY.parquet          src/ingest/sources.py
          ─► data/db/nfl.duckdb: player_game, team_game      src/ingest/build_db.py
          ─► point-in-time stat averages (as_of guard)       src/features/
          ─► projected stat line → fantasy points            src/models/ + src/scoring.py
          ─► walk-forward backtest                           src/eval/      → reports/backtest_half_ppr.md
          ─► weekly log before kickoff, scored afterward     src/predict/   → predictions/, reports/live_scores.md
```

| Layer | Location | Contents |
|---|---|---|
| raw | `data/raw/` | Unmodified nflreadpy pulls, one file per source and season (gitignored) |
| core | `data/db/nfl.duckdb` | `player_game`, `team_game`, `player_id_map`, `raw_*` views (gitignored) |
| features | built on demand | Point-in-time averages, `<method>__<stat>` |
| predictions | `predictions/<season>_wk<WW>.parquet` | Every model's projected line, logged before kickoff (committed) |
| scores | `predictions/scored/`, `reports/` | Graded logs and the backtest and live summaries (committed) |
| dashboard data | `reports/data/` | Small backtest summary tables written by `make backtest` (committed) |

Players are keyed on the nflverse/GSIS `player_id`, never on names.

## Projected stat line

| Group | Stats |
|---|---|
| Passing | attempts, completions, passing_yards, passing_tds, passing_interceptions |
| Rushing | carries, rushing_yards, rushing_tds |
| Receiving | targets, receptions, receiving_yards, receiving_tds |
| Misc | fumbles_lost, two_pt_conversions |

## Sources

Play-by-play, player stats, team stats, schedules (with spread and total lines), snap counts, Next Gen Stats,
FTN charting (2022 onward), weekly rosters, depth charts, injuries, participation (2016–2025; it lags
about a season), FantasyPros rankings (weekly ECR is archived from the first run onward, because it can't be backfilled), and
the ff player ID map.

## Layout

```
src/scoring.py   the one definition of the stat line and of fantasy scoring
src/ingest/      one idempotent function per source, plus the DuckDB build
src/features/    as_of guard, stat averages, context features (role, trend, matchup, lines, availability)
src/models/      StatModel interface, average-based models, context model (LightGBM)
src/eval/        walk-forward backtest, metrics, projection ranges (uncertainty.py)
src/predict/     weekly log and scoring; sportsbook comparison (lines.py)
src/ingest/odds.py  sportsbook props from The Odds API
scripts/         CLI entry points (wrapped by the Makefile)
dashboard/       Streamlit app (make dashboard)
tests/           leakage tests, scoring and database integrity
notebooks/       exploration only (nothing downstream depends on them)
predictions/     weekly prediction log; context/ holds each week's last-5 games and ruled-out list
reports/         backtest and live-score summaries; reports/data/ feeds the dashboard
```
