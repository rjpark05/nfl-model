# Walk-forward backtest (half_ppr)

Target weeks: (2019, 1) to (2026, 13) (regular season, 137 weeks). Universe: players who played that week and have at least one prior game (52,501 player-games). Fantasy-point metrics are computed per position-week, then averaged. Points come from the projected stat line.

## Fantasy points

| model | position_weeks | mae | spearman | top_n_hit |
|---|---|---|---|---|
| avg_ewm | 548 | 4.052 | 0.636 | 0.51 |
| avg_shrunk | 548 | 4.064 | 0.63 | 0.504 |
| avg_season | 548 | 4.102 | 0.623 | 0.492 |
| avg_last5 | 548 | 4.148 | 0.617 | 0.492 |
| avg_last3 | 548 | 4.256 | 0.604 | 0.481 |

## Fantasy-point MAE by position

| fantasy_pos | avg_ewm | avg_last3 | avg_last5 | avg_season | avg_shrunk |
|---|---|---|---|---|---|
| QB | 6.294 | 6.562 | 6.434 | 6.386 | 6.362 |
| RB | 3.679 | 3.858 | 3.777 | 3.706 | 3.685 |
| TE | 2.515 | 2.67 | 2.581 | 2.525 | 2.493 |
| WR | 3.719 | 3.932 | 3.802 | 3.791 | 3.715 |

## Fantasy-point MAE by season

| season | avg_ewm | avg_last3 | avg_last5 | avg_season | avg_shrunk |
|---|---|---|---|---|---|
| 2019 | 4.202 | 4.418 | 4.304 | 4.338 | 4.236 |
| 2020 | 4.167 | 4.433 | 4.307 | 4.244 | 4.183 |
| 2021 | 4.083 | 4.299 | 4.173 | 4.13 | 4.102 |
| 2022 | 3.941 | 4.168 | 4.076 | 3.997 | 3.911 |
| 2023 | 3.907 | 4.077 | 3.94 | 3.918 | 3.941 |
| 2024 | 3.961 | 4.117 | 4.062 | 3.942 | 3.978 |
| 2025 | 4.112 | 4.28 | 4.199 | 4.097 | 4.094 |
| 2026 | 4.056 | 4.278 | 4.144 | 4.194 | 4.085 |

## Stat MAE by position (per player-game)

| fantasy_pos | stat | actual_mean | avg_ewm | avg_last3 | avg_last5 | avg_season | avg_shrunk |
|---|---|---|---|---|---|---|---|
| QB | attempts | 27.17 | 8.606 | 8.815 | 8.763 | 8.582 | 8.816 |
| QB | carries | 3.31 | 1.827 | 1.951 | 1.887 | 1.906 | 1.837 |
| QB | completions | 17.54 | 5.829 | 5.994 | 5.952 | 5.828 | 5.96 |
| QB | passing_interceptions | 0.61 | 0.669 | 0.695 | 0.68 | 0.668 | 0.664 |
| QB | passing_tds | 1.22 | 0.851 | 0.889 | 0.869 | 0.865 | 0.85 |
| QB | passing_yards | 193.58 | 68.93 | 71.343 | 70.387 | 69.278 | 70.157 |
| QB | rushing_tds | 0.16 | 0.243 | 0.24 | 0.241 | 0.242 | 0.244 |
| QB | rushing_yards | 14.44 | 11.359 | 12.113 | 11.719 | 11.538 | 11.379 |
| RB | carries | 6.3 | 3.037 | 3.069 | 3.081 | 3.028 | 3.091 |
| RB | receiving_tds | 0.05 | 0.096 | 0.094 | 0.094 | 0.094 | 0.095 |
| RB | receiving_yards | 10.16 | 9.156 | 9.628 | 9.392 | 9.301 | 9.125 |
| RB | receptions | 1.36 | 1.001 | 1.035 | 1.019 | 1.014 | 1.003 |
| RB | rushing_tds | 0.2 | 0.266 | 0.267 | 0.266 | 0.262 | 0.265 |
| RB | rushing_yards | 27.04 | 16.761 | 17.344 | 17.09 | 16.781 | 16.8 |
| RB | targets | 1.75 | 1.186 | 1.232 | 1.213 | 1.203 | 1.189 |
| TE | receiving_tds | 0.13 | 0.201 | 0.199 | 0.2 | 0.196 | 0.199 |
| TE | receiving_yards | 16.75 | 12.403 | 13.129 | 12.673 | 12.415 | 12.315 |
| TE | receptions | 1.61 | 1.042 | 1.092 | 1.061 | 1.048 | 1.042 |
| TE | targets | 2.3 | 1.312 | 1.362 | 1.334 | 1.318 | 1.317 |
| WR | receiving_tds | 0.18 | 0.27 | 0.269 | 0.268 | 0.268 | 0.27 |
| WR | receiving_yards | 30.07 | 20.127 | 21.173 | 20.607 | 20.557 | 20.102 |
| WR | receptions | 2.37 | 1.349 | 1.405 | 1.376 | 1.374 | 1.354 |
| WR | targets | 3.75 | 1.868 | 1.946 | 1.903 | 1.895 | 1.882 |
