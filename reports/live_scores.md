# Live prediction log: scored weeks

Weeks scored: 2026 wk14. Only predictions logged before kickoff are included. Players who were projected but didn't play are excluded from the metrics and counted separately below.

## All scored weeks

| model | position_weeks | mae | spearman | top_n_hit |
|---|---|---|---|---|
| gbm_context | 4 | 4.455 | 0.516 | 0.646 |
| avg_ewm | 4 | 4.66 | 0.478 | 0.583 |
| avg_shrunk | 4 | 4.76 | 0.475 | 0.573 |
| avg_last3 | 4 | 4.895 | 0.447 | 0.604 |
| avg_season | 4 | 4.987 | 0.419 | 0.562 |
| avg_last5 | 4 | 5.0 | 0.435 | 0.562 |

## By week

| season | week | avg_ewm | avg_last3 | avg_last5 | avg_season | avg_shrunk | gbm_context |
|---|---|---|---|---|---|---|---|
| 2026 | 14 | 4.66 | 4.895 | 5.0 | 4.987 | 4.76 | 4.455 |

## Projected but did not play

| model | players |
|---|---|
| avg_ewm | 81 |
| avg_last3 | 81 |
| avg_last5 | 81 |
| avg_season | 81 |
| avg_shrunk | 81 |
| gbm_context | 81 |

## Rankings vs FantasyPros expert consensus

Same players (ranked by both), per position-week. MAE doesn't apply to a rank, so compare spearman and top_n_hit.

| model | position_weeks | spearman | top_n_hit |
|---|---|---|---|
| fantasypros_ecr | 4 | 0.405 | 0.594 |
| gbm_context | 4 | 0.396 | 0.646 |
