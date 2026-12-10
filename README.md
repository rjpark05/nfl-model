# nfl-model

An internal NFL data warehouse and weekly fantasy projection system. It covers QB, RB, WR, and TE
players and team defenses, with data from 2018 to the current season. Each year's data is
added to the same database.

## Goals

1. **One rebuildable database.** All data comes from [nflverse](https://github.com/nflverse) through
   `nflreadpy`. Nothing is edited by hand. Running the scripts rebuilds everything, and adding a season
   is one command.
2. **Week-to-week projections** for fantasy points (PPR, half-PPR, and standard are all stored; PPR is the default target),
   plus player valuation.
3. **No leakage.** Every feature for week *W* uses only data from before week *W*. All feature code
   goes through one `as_of` guard (`src/features/asof.py`), and tests check it.
4. **Honest evaluation.** Validation is walk-forward only: train through week W‑1, predict week W, then roll forward.
   Models are scored with MAE, Spearman rank correlation within each position-week, and top-N hit rate.
   Every model is compared against the baselines.
5. **Decomposed models, not direct fantasy-point regression.** The chain is team plays, then pass/rush split,
   then player share, then yards and TD rates (Poisson or negative binomial for counts), then fantasy points.

## Data layers

| Layer | Location | Contents |
|---|---|---|
| raw | `data/raw/<source>/season=YYYY.parquet` | Unmodified nflreadpy pulls, one file per source and season |
| core | `data/db/nfl.duckdb` | `player_game` (one row per player and game) and `team_game` (one row per team and game), plus `raw_*` views |
| features | `data/processed/` and DuckDB `features_*` | Point-in-time features, built only through `as_of` |
| predictions | `predictions/<season>_wk<WW>.parquet` | Predictions logged before kickoff and scored afterward |

Players are keyed on the nflverse/GSIS `player_id`, never on names.

## Sources

Play-by-play, player stats, team stats, schedules (with spread and total lines), snap counts, Next Gen Stats
(passing, rushing, receiving), FTN charting (2022 onward), weekly rosters, depth charts, injuries,
FantasyPros rankings (`load_ff_rankings`), and the ff player ID map.

## Usage

```bash
/opt/anaconda3/bin/python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python -m scripts.backfill              # 2018 → current season: raw + DuckDB
.venv/bin/python -m scripts.update_season         # refresh the current season (run weekly)
.venv/bin/python -m scripts.update_season --season 2027   # add a new season
.venv/bin/python -m scripts.backtest              # walk-forward backtest of the models
.venv/bin/python -m pytest
```

## Layout

```
src/ingest/    one idempotent function per source, plus the DuckDB build
src/features/  as_of guard, rolling/EWM features, opponent adjustment
src/models/    baselines, ridge, lgbm, hierarchical
src/eval/      walk-forward backtest, metrics
scripts/       CLI entry points
tests/         leakage tests and others
notebooks/     exploration only (nothing downstream depends on them)
predictions/   weekly prediction log
reports/       backtest summaries (committed, to track progress over time)
```

## Roadmap

- [x] Scaffold
- [x] Ingest and backfill 2018 onward
- [x] `player_game` / `team_game` core tables
- [x] Baselines and walk-forward backtest
- [ ] Opportunity features (shares, WOPR, routes, red zone), EWM, shrunk efficiency
- [ ] Team tendency and opponent-adjusted defense features
- [ ] Ridge / elastic net, then LightGBM per position, then a hierarchical model, then quantiles
- [ ] Decomposed volume × share × efficiency pipeline
- [ ] Weekly predict / score loop
