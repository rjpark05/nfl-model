# Live prediction log: scored weeks

Weeks scored: 2026 wk14. Only predictions logged before kickoff are included. Players who were projected but didn't play are excluded from the metrics and counted separately below.

## All scored weeks

| model | position_weeks | mae | spearman | top_n_hit |
|---|---|---|---|---|
| avg_shrunk | 4 | 3.749 | 0.84 | 0.344 |
| avg_last5 | 4 | 3.859 | 0.795 | 0.344 |
| avg_ewm | 4 | 4.062 | 0.84 | 0.344 |
| avg_season | 4 | 4.121 | 0.827 | 0.344 |
| gbm_context | 4 | 4.377 | 0.819 | 0.344 |
| avg_last3 | 4 | 4.592 | 0.308 | 0.344 |

## By week

| season | week | avg_ewm | avg_last3 | avg_last5 | avg_season | avg_shrunk | gbm_context |
|---|---|---|---|---|---|---|---|
| 2026 | 14 | 4.062 | 4.592 | 3.859 | 4.121 | 3.749 | 4.377 |

## Projected but did not play

| model | players |
|---|---|
| avg_ewm | 5 |
| avg_last3 | 5 |
| avg_last5 | 5 |
| avg_season | 5 |
| avg_shrunk | 5 |
| gbm_context | 5 |

## Rankings vs FantasyPros expert consensus

Same players (ranked by both), per position-week. MAE doesn't apply to a rank, so compare spearman and top_n_hit.

| model | position_weeks | spearman | top_n_hit |
|---|---|---|---|
| fantasypros_ecr | 4 | 0.913 | 0.26 |
| gbm_context | 4 | 0.862 | 0.26 |
