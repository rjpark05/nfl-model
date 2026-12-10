# Walk-forward backtest: fp_ppr

Target weeks: (2019, 1) to (2026, 13) (regular season, 137 weeks). Universe: players who played that week and have at least one prior game. Metrics are computed per position-week, then averaged.

## Overall

| model | position_weeks | mae | spearman | top_n_hit |
|---|---|---|---|---|
| last3 | 548 | 4.599 | 0.612 | 0.489 |
| last5 | 548 | 4.483 | 0.625 | 0.506 |
| season_avg | 548 | 4.434 | 0.63 | 0.508 |

## By position

| model | fantasy_pos | position_weeks | mae | spearman | top_n_hit |
|---|---|---|---|---|---|
| last3 | QB | 137 | 6.57 | 0.477 | 0.509 |
| last3 | RB | 137 | 4.16 | 0.717 | 0.582 |
| last3 | TE | 137 | 3.139 | 0.614 | 0.431 |
| last3 | WR | 137 | 4.526 | 0.64 | 0.435 |
| last5 | QB | 137 | 6.442 | 0.488 | 0.512 |
| last5 | RB | 137 | 4.075 | 0.724 | 0.59 |
| last5 | TE | 137 | 3.033 | 0.632 | 0.465 |
| last5 | WR | 137 | 4.384 | 0.655 | 0.457 |
| season_avg | QB | 137 | 6.392 | 0.49 | 0.516 |
| season_avg | RB | 137 | 4.0 | 0.732 | 0.604 |
| season_avg | TE | 137 | 2.974 | 0.639 | 0.454 |
| season_avg | WR | 137 | 4.368 | 0.658 | 0.456 |

## MAE by season

| season | last3 | last5 | season_avg |
|---|---|---|---|
| 2019 | 4.774 | 4.655 | 4.689 |
| 2020 | 4.793 | 4.657 | 4.586 |
| 2021 | 4.65 | 4.512 | 4.466 |
| 2022 | 4.528 | 4.422 | 4.343 |
| 2023 | 4.408 | 4.267 | 4.244 |
| 2024 | 4.456 | 4.394 | 4.271 |
| 2025 | 4.599 | 4.513 | 4.403 |
| 2026 | 4.605 | 4.458 | 4.512 |
