# Walk-forward backtest (half_ppr)

Target weeks: (2019, 1) to (2026, 13) (regular season, 137 weeks). Each week is predicted by models trained only on earlier weeks (2018 on). Universe: players who played that week and have at least one prior game (52,501 player-games). Fantasy-point metrics are computed per position-week, then averaged. Points come from the projected stat line.

Model design was decided on the development seasons (2019-2023); 2024 onward is the holdout.

## Fantasy points

| model | position_weeks | mae | spearman | top_n_hit |
|---|---|---|---|---|
| gbm_context | 548 | 3.962 | 0.66 | 0.521 |
| avg_ewm | 548 | 4.052 | 0.636 | 0.51 |
| avg_shrunk | 548 | 4.064 | 0.63 | 0.504 |
| avg_season | 548 | 4.102 | 0.623 | 0.492 |
| avg_last5 | 548 | 4.148 | 0.617 | 0.492 |
| avg_last3 | 548 | 4.256 | 0.604 | 0.481 |

## By period

| model | period | position_weeks | mae | spearman | top_n_hit |
|---|---|---|---|---|---|
| gbm_context | dev 2019-2023 | 352 | 4.003 | 0.653 | 0.52 |
| avg_ewm | dev 2019-2023 | 352 | 4.057 | 0.634 | 0.508 |
| avg_shrunk | dev 2019-2023 | 352 | 4.072 | 0.629 | 0.504 |
| avg_season | dev 2019-2023 | 352 | 4.122 | 0.621 | 0.488 |
| avg_last5 | dev 2019-2023 | 352 | 4.157 | 0.615 | 0.487 |
| avg_last3 | dev 2019-2023 | 352 | 4.276 | 0.601 | 0.477 |
| gbm_context | holdout 2024+ | 196 | 3.888 | 0.672 | 0.523 |
| avg_ewm | holdout 2024+ | 196 | 4.042 | 0.64 | 0.513 |
| avg_shrunk | holdout 2024+ | 196 | 4.049 | 0.632 | 0.504 |
| avg_season | holdout 2024+ | 196 | 4.066 | 0.626 | 0.5 |
| avg_last5 | holdout 2024+ | 196 | 4.134 | 0.621 | 0.503 |
| avg_last3 | holdout 2024+ | 196 | 4.22 | 0.609 | 0.487 |

## gbm_context vs avg_ewm, week by week

`diff` is gbm_context minus avg_ewm, averaged over weeks (negative MAE = gbm_context better), with a bootstrap 95% CI over weeks. `challenger_win_rate` is the share of position-weeks it wins, ties excluded (top-N hit rates often tie).

| period | metric | diff | ci_lo | ci_hi | challenger_win_rate | ties | position_weeks |
|---|---|---|---|---|---|---|---|
| Development (2019-2023) | mae | -0.054 | -0.085 | -0.025 | 0.585 | 0 | 352 |
| Development (2019-2023) | spearman | 0.02 | 0.015 | 0.025 | 0.739 | 0 | 352 |
| Development (2019-2023) | top_n_hit | 0.012 | 0.003 | 0.021 | 0.585 | 104 | 352 |
| Holdout (2024+) | mae | -0.153 | -0.189 | -0.119 | 0.719 | 0 | 196 |
| Holdout (2024+) | spearman | 0.033 | 0.026 | 0.04 | 0.846 | 1 | 196 |
| Holdout (2024+) | top_n_hit | 0.009 | -0.003 | 0.022 | 0.571 | 63 | 196 |
| All | mae | -0.09 | -0.114 | -0.064 | 0.633 | 0 | 548 |
| All | spearman | 0.024 | 0.02 | 0.029 | 0.777 | 1 | 548 |
| All | top_n_hit | 0.011 | 0.004 | 0.018 | 0.58 | 167 | 548 |

## Volume (per player-game)

| fantasy_pos | stat | model | mae | bias |
|---|---|---|---|---|
| QB | attempts | gbm_context | 8.008 | 0.383 |
| QB | attempts | avg_season | 8.582 | -0.298 |
| QB | attempts | avg_ewm | 8.606 | 0.234 |
| QB | attempts | avg_last5 | 8.763 | 0.121 |
| QB | attempts | avg_last3 | 8.815 | 0.111 |
| QB | attempts | avg_shrunk | 8.816 | -0.249 |
| RB | carries | gbm_context | 2.89 | -0.07 |
| RB | carries | avg_season | 3.028 | -0.236 |
| RB | carries | avg_ewm | 3.037 | -0.006 |
| RB | carries | avg_last3 | 3.069 | -0.045 |
| RB | carries | avg_last5 | 3.081 | -0.033 |
| RB | carries | avg_shrunk | 3.091 | -0.143 |
| TE | targets | gbm_context | 1.308 | 0.035 |
| TE | targets | avg_ewm | 1.312 | 0.009 |
| TE | targets | avg_shrunk | 1.317 | -0.06 |
| TE | targets | avg_season | 1.318 | -0.107 |
| TE | targets | avg_last5 | 1.334 | 0.001 |
| TE | targets | avg_last3 | 1.362 | 0.0 |
| WR | targets | gbm_context | 1.801 | -0.016 |
| WR | targets | avg_ewm | 1.868 | 0.057 |
| WR | targets | avg_shrunk | 1.882 | -0.0 |
| WR | targets | avg_season | 1.895 | -0.047 |
| WR | targets | avg_last5 | 1.903 | 0.03 |
| WR | targets | avg_last3 | 1.946 | 0.023 |

## Situations (fantasy-point MAE per player-game)

| segment | gbm_context | avg_ewm | player_games | change_% |
|---|---|---|---|---|
| Listed questionable | 3.992 | 4.321 | 2127 | -7.6 |
| Back from 2+ weeks away | 3.241 | 3.487 | 3742 | -7.0 |
| Volume trending down (last 5) | 4.568 | 4.838 | 9177 | -5.6 |
| Tough matchup (bottom-8 defense vs position) | 3.457 | 3.593 | 13078 | -3.8 |
| Low total (40 or less) | 3.337 | 3.467 | 6796 | -3.7 |
| Team's starting QB out | 3.319 | 3.413 | 1665 | -2.8 |
| Volume trending up (last 5) | 5.014 | 5.116 | 9211 | -2.0 |
| All player-games | 3.6 | 3.668 | 52501 | -1.9 |
| Big underdog (7+ points) | 3.385 | 3.444 | 7459 | -1.7 |
| Big favorite (7+ points) | 3.728 | 3.789 | 7662 | -1.6 |
| Teammate(s) newly out: 10%+ of carries vacated | 3.641 | 3.67 | 7435 | -0.8 |
| High total (48+) | 3.822 | 3.854 | 14236 | -0.8 |
| Soft matchup (top-8 defense vs position) | 3.78 | 3.806 | 13088 | -0.7 |
| Teammate(s) newly out: 10%+ of targets vacated | 3.641 | 3.658 | 10254 | -0.5 |

## What drives the volume projections (gbm_context, share of model gain)

| group | attempts | carries | targets |
|---|---|---|---|
| Recent form | 0.662 | 0.683 | 0.679 |
| Role & usage | 0.025 | 0.213 | 0.24 |
| Last-5 trend | 0.1 | 0.029 | 0.027 |
| Availability | 0.018 | 0.023 | 0.018 |
| Opponent defense | 0.043 | 0.021 | 0.016 |
| Team offense | 0.031 | 0.013 | 0.01 |
| Efficiency | 0.017 | 0.009 | 0.005 |
| Vegas lines | 0.097 | 0.005 | 0.003 |
| Venue & rest | 0.007 | 0.004 | 0.003 |

## Fantasy-point MAE by position

| fantasy_pos | avg_ewm | avg_last3 | avg_last5 | avg_season | avg_shrunk | gbm_context |
|---|---|---|---|---|---|---|
| QB | 6.294 | 6.562 | 6.434 | 6.386 | 6.362 | 6.086 |
| RB | 3.679 | 3.858 | 3.777 | 3.706 | 3.685 | 3.627 |
| TE | 2.515 | 2.67 | 2.581 | 2.525 | 2.493 | 2.481 |
| WR | 3.719 | 3.932 | 3.802 | 3.791 | 3.715 | 3.653 |

## Fantasy-point MAE by season

| season | avg_ewm | avg_last3 | avg_last5 | avg_season | avg_shrunk | gbm_context |
|---|---|---|---|---|---|---|
| 2019 | 4.202 | 4.418 | 4.304 | 4.338 | 4.236 | 4.224 |
| 2020 | 4.167 | 4.433 | 4.307 | 4.244 | 4.183 | 4.162 |
| 2021 | 4.083 | 4.299 | 4.173 | 4.13 | 4.102 | 4.029 |
| 2022 | 3.941 | 4.168 | 4.076 | 3.997 | 3.911 | 3.823 |
| 2023 | 3.907 | 4.077 | 3.94 | 3.918 | 3.941 | 3.797 |
| 2024 | 3.961 | 4.117 | 4.062 | 3.942 | 3.978 | 3.857 |
| 2025 | 4.112 | 4.28 | 4.199 | 4.097 | 4.094 | 3.921 |
| 2026 | 4.056 | 4.278 | 4.144 | 4.194 | 4.085 | 3.886 |

## Stat MAE by position (per player-game)

| fantasy_pos | stat | actual_mean | avg_ewm | avg_last3 | avg_last5 | avg_season | avg_shrunk | gbm_context |
|---|---|---|---|---|---|---|---|---|
| QB | attempts | 27.17 | 8.606 | 8.815 | 8.763 | 8.582 | 8.816 | 8.008 |
| QB | carries | 3.31 | 1.827 | 1.951 | 1.887 | 1.906 | 1.837 | 1.808 |
| QB | completions | 17.54 | 5.829 | 5.994 | 5.952 | 5.828 | 5.96 | 5.483 |
| QB | passing_interceptions | 0.61 | 0.669 | 0.695 | 0.68 | 0.668 | 0.664 | 0.646 |
| QB | passing_tds | 1.22 | 0.851 | 0.889 | 0.869 | 0.865 | 0.85 | 0.839 |
| QB | passing_yards | 193.58 | 68.93 | 71.343 | 70.387 | 69.278 | 70.157 | 65.089 |
| QB | rushing_tds | 0.16 | 0.243 | 0.24 | 0.241 | 0.242 | 0.244 | 0.238 |
| QB | rushing_yards | 14.44 | 11.359 | 12.113 | 11.719 | 11.538 | 11.379 | 11.518 |
| RB | carries | 6.3 | 3.037 | 3.069 | 3.081 | 3.028 | 3.091 | 2.89 |
| RB | receiving_tds | 0.05 | 0.096 | 0.094 | 0.094 | 0.094 | 0.095 | 0.095 |
| RB | receiving_yards | 10.16 | 9.156 | 9.628 | 9.392 | 9.301 | 9.125 | 9.287 |
| RB | receptions | 1.36 | 1.001 | 1.035 | 1.019 | 1.014 | 1.003 | 0.991 |
| RB | rushing_tds | 0.2 | 0.266 | 0.267 | 0.266 | 0.262 | 0.265 | 0.269 |
| RB | rushing_yards | 27.04 | 16.761 | 17.344 | 17.09 | 16.781 | 16.8 | 16.821 |
| RB | targets | 1.75 | 1.186 | 1.232 | 1.213 | 1.203 | 1.189 | 1.176 |
| TE | receiving_tds | 0.13 | 0.201 | 0.199 | 0.2 | 0.196 | 0.199 | 0.197 |
| TE | receiving_yards | 16.75 | 12.403 | 13.129 | 12.673 | 12.415 | 12.315 | 12.514 |
| TE | receptions | 1.61 | 1.042 | 1.092 | 1.061 | 1.048 | 1.042 | 1.042 |
| TE | targets | 2.3 | 1.312 | 1.362 | 1.334 | 1.318 | 1.317 | 1.308 |
| WR | receiving_tds | 0.18 | 0.27 | 0.269 | 0.268 | 0.268 | 0.27 | 0.27 |
| WR | receiving_yards | 30.07 | 20.127 | 21.173 | 20.607 | 20.557 | 20.102 | 19.93 |
| WR | receptions | 2.37 | 1.349 | 1.405 | 1.376 | 1.374 | 1.354 | 1.326 |
| WR | targets | 3.75 | 1.868 | 1.946 | 1.903 | 1.895 | 1.882 | 1.801 |
