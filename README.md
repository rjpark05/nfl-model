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
| Sportsbook lines | Player props from 10 books and exchanges, valued against the market consensus and the model: market chance, model chance, our blended chance, edge at the best price. | `make lines` with an Odds API key (local only) |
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
make lines            # optional: archive player props from 10 books for the comparison (asks for an Odds API key)
git add predictions && git commit -m "Week N refresh"
```

`make predict-refresh` replaces only rows for games that haven't kicked off, so Thursday's projections for
the Thursday game stay exactly as first logged. The final injury designations (Out / Doubtful) come out
on Friday, so refreshing on the weekend is what removes players ruled out for Sunday.

Other commands: `make backfill` (first run, downloads 2018+ data, takes a while), `make update`, `make db`,
`make backtest`, `make test`, `make dashboard`, `make new-season SEASON=2027`.

## The context model and how it's evaluated

`gbm_context` (`src/models/gbm.py`) projects each stat with its own LightGBM model, then scores the stat
line like every other model. QB, RB, WR and TE only. Its inputs (`src/features/context.py`):

| Group | Features |
|---|---|
| Recent form | the stat averages (last 3, last 5, EWM, season, shrunk season) |
| Role & usage | snap share, target share, carry share, red-zone and goal-line shares, air-yards share (EWM and last 5) |
| Last-5 trend | slope of targets, carries, pass attempts, snap share and fantasy points over the last 5 games; weeks since last game; changed teams |
| Efficiency | yards per target / carry / attempt, catch rate, TD rates (last 16 games) |
| Team offense | plays, dropbacks, rushes, neutral-situation pass rate, pass rate over expected, EPA per play, points |
| Opponent defense | EPA allowed (overall, pass, rush), sacks, points allowed, and what it allowed to the position: fantasy points, targets, carries, yards, TDs (index vs league average, and rank) |
| Vegas lines | team implied total, spread, game total |
| Venue & rest | home/away, rest days and rest advantage, dome, division game, primetime, short week |
| Availability | own Questionable/Doubtful status; target, carry and air-yards share of teammates newly out (played last game, Out/Doubtful or off the active roster now) or newly back; starting QB out |

Players ruled Out aren't projected. Everything from past games goes through the `as_of` guard, and a
leakage test corrupts every future game and team result and requires identical features. The target
week's schedule, lines and injury report are used as pre-game information. (Backtest caveat: nflverse
lines are closing lines, slightly sharper than Thursday's.)

**Evaluation.** Walk-forward from 2019: every week is predicted by a model trained only on earlier weeks.
Design decisions were made on 2019–2023; 2024–2026 is a holdout. Against the best average (`avg_ewm`), on
the holdout:

| | avg_ewm | gbm_context | difference (95% CI) | weeks won |
|---|---|---|---|---|
| Fantasy-point MAE | 4.04 | 3.89 | −0.15 (−0.19 to −0.12) | 72% |
| Rank correlation (Spearman, within position-week) | 0.640 | 0.672 | +0.033 (+0.026 to +0.040) | 85% |
| Top-N hit rate | 51.3% | 52.3% | +0.9 pts (−0.3 to +2.2) | 57% (ties excluded) |

Volume is where it gains most: QB pass-attempt MAE 8.0 vs 8.6, RB carries 2.89 vs 3.04, WR targets 1.80
vs 1.87. It helps most for players listed questionable (−7.6% MAE), players back from 2+ weeks away (−7.0%),
players whose volume is trending down (−5.6%) and tough matchups (−3.8%). It barely helps when a teammate
is newly out (−0.5% to −0.8%), so that's the next thing to improve. Recent form and role carry most of
the model's weight; Vegas lines matter most for QB attempts. The full report, with calibration and
per-stat bias, is in `reports/backtest_half_ppr.md` and the dashboard's Model evaluation tab. The floor and
ceiling (10th/90th percentile) come from the model's own out-of-sample misses (`src/eval/uncertainty.py`).

## Sportsbook comparison (optional)

The Sportsbook lines tab values player props (passing yards, TDs and attempts; rushing yards and
attempts; receptions and receiving yards) from [The Odds API](https://the-odds-api.com), across 10
books: DraftKings, FanDuel, BetMGM, ESPN Bet, BetRivers, Hard Rock, BetOnline, LowVig, and the Novig and
Kalshi exchanges. Up to 10 books cost the same credits as one, so every pull takes all of them
(`ODDS_BOOKS=key1,key2,...` overrides; the docs don't say which exchanges carry player props, so some
may come back empty).

1. Get a free key there. The free plan has 500 credits a month; one full-week pull costs about 112.
2. `make lines` before the games. If `ODDS_API_KEY` isn't set and no key is cached, it asks for the key
   (typed hidden). The key is cached outside the repo in `~/.cache/nfl-model/odds_api_key.json`, readable
   only by you, and kept until it runs out of credits or is rejected; then it's dropped and the next
   `make lines` asks again (free-plan credits reset monthly). `make lines FORGET_KEY=1` clears it sooner.
   `export ODDS_API_KEY=...` still works and takes priority. Never commit the key.
3. Run `make lines` again closer to kickoff for sharper lines; the latest pull
   before each game is the one compared and graded.

**How a prop is valued** (`picks()` in `src/predict/lines.py`):

1. *Market chance:* the other books' average no-vig chance at the same line. A book out of line with
   the rest stands out against it.
2. *Model chance:* the context model's chance from its own past misses, minus its slate-wide lean.
3. *Our chance* = market + **K** x (model - market). K is how much of the model's disagreement to
   believe. `make score` re-learns it from every settled bet (`learned_k` in `src/eval/market.py`), pulled
   toward 0.25 so one odd week can't swing it: when the model's big disagreements lose, K falls. On 2026
   week 14's first 345 settled bets, trusting the model fully did worse than the market alone, and
   K = 0.26 did best.
4. *Edge and EV* at the best price across all books, vig included. A price that beats the consensus
   has an edge even when the model has no opinion: that's line shopping.

| Tier | Rule | Color |
|---|---|---|
| ●● Strong | worth ≥ $4 per $100 at our chance | green |
| ● Lean | worth ≥ $1.50 per $100 | light green |
| ⚠ Check news | model and market more than 20 pts apart, the model ≥ 80% sure, or the line and the projection disagree about the player's role (e.g. 27.5 pass attempts vs a projection of 15) | amber |
| Pass | everything else | none |

Check news exists because the biggest disagreements are mostly the model missing news: on week 14, the
bets where the model and the books were 20+ pts apart went 16-25. The dollar cut-offs are judgment calls.
Research, not betting advice.

Filter by team, position, player, stat, book and tier. Click a row to see the market, model and blended
chances, the line drawn against the model's range of outcomes and the player's last 5 games, and the
context behind the projection.

Below the picks, a scatter of model projection against the book's line for one stat, with a least-squares
fit (slope, intercept, R²), shows where the model and the books agree and where they part ways.

**Track record.** `make score` records the week's picks from the full slate, exactly as the tab shows
them, in `data/processed/pick_ledger.parquet` (local, not committed), and grades them as games finish.
Run it as often as you like during the week: a pick locks when its game kicks off (later line pulls,
model refreshes or cut-off changes don't touch it), unplayed games show as pending, and a player who
doesn't play voids the bet. `make score RERECORD=1` rebuilds a week's picks from scratch.

The Strong picks are tracked as single $100 bets at the best price across the books, in the tab's
Track record section and in `reports/live_props.md`: each bet's price, what it pays if it hits, its EV
(model chance x payout - chance of losing x $100), the result and the profit, plus **weekly EV** (the
week's bets added up) and **lifetime EV** (the running total) next to actual profit. Profit that keeps
falling short of EV means the model is overconfident. About 52.4% wins breaks even at -110.

**Model check.** Below the track record, and in `reports/model_check.md` (local), `make score` checks
whether the edge is real, using every settled bet in every tier (Strong alone takes most of a season to
say anything). Nothing here changes the picks.
- *Calibration:* of the bets the model gave a 60% chance, how many won, next to the books' own no-vig
  chances on the same bets, overall and by stat and side. Once there are 300 settled bets, a logistic
  fit of the results on both chances shows how much weight the model deserves next to the market.
- *Closing line value:* whether the line moved toward each pick between the week's first pull and its
  last before kickoff. It's a faster signal than wins and losses, and it needs two `make lines` runs in
  the week: one midweek and one a few hours before kickoff.

Props are stored in `data/raw/odds_props/` and are not committed (check The Odds API's terms before
publishing their data). Historical props aren't on the free plan, so the comparison starts from your
first pull. `make score` also grades each line against the model (the line's error vs the model's error,
and which side the result landed on) in `data/processed/lines_scored/`.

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
