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
3. **Averages first.** The current models are averages of each stat (last-N, EWM, season, shrunk
   season). Later models have to beat them in the backtest to replace them.
4. **No leakage.** Every feature for week *W* uses only data from before week *W*. All feature code goes
   through one guard (`src/features/asof.py`), and tests check it.
5. **Honest evaluation.** Validation is walk-forward only. Models are scored with MAE, Spearman rank
   correlation within each position-week, top-N hit rate, and per-stat MAE and bias. Live projections
   are logged before kickoff and scored afterward.

## Weekly workflow

```bash
make score      # Tue/Wed: refresh data, grade last week's log -> reports/live_scores.md
make predict    # Thu before TNF: refresh data, log this week's projections -> predictions/
git add predictions && git commit -m "Week N projections"   # timestamps the log
```

Other commands: `make backfill` (first run), `make update`, `make db`, `make backtest`, `make test`,
`make new-season SEASON=2027`.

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
src/features/    as_of guard, stat averages
src/models/      StatModel interface, average-based models
src/eval/        walk-forward backtest, metrics
src/predict/     weekly log and scoring
scripts/         CLI entry points (wrapped by the Makefile)
tests/           leakage tests, scoring and database integrity
notebooks/       exploration only (nothing downstream depends on them)
predictions/     weekly prediction log
reports/         backtest and live-score summaries
```
