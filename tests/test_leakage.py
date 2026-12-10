"""Proof that features and the backtest never see data from the target week or later.

The core test is a perturbation test: build features as of (S, W), then corrupt every row at or
after (S, W) (change values, add fake future games, delete rows) and rebuild. If any feature
changes, it read the future.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.config import DB_PATH
from src.eval.backtest import walk_forward
from src.features.asof import LeakageError, as_of, build_point_in_time, key_expr, week_key
from src.features.player_averages import averages_state
from src.models.base import StatModel
from src.scoring import STATS


def synthetic_games(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for season in (2020, 2021):
        for week in range(1, 18):
            for pid in range(20):
                if rng.random() < 0.85:
                    row = dict(season=season, week=week, player_id=f"p{pid}", fantasy_pos="WR", team="AAA",
                               game_type="REG", snap_share=rng.random(), target_share=rng.random() / 3,
                               fp_half_ppr=float(rng.gamma(2, 5)))
                    row.update({st: float(rng.poisson(4)) for st in STATS})
                    rows.append(row)
    return pl.DataFrame(rows).with_columns(pl.col("season", "week").cast(pl.Int32))


def corrupt_future(df: pl.DataFrame, season: int, week: int, seed: int = 1) -> pl.DataFrame:
    k = week_key(season, week)
    past = df.filter(key_expr() < k)
    future = df.filter(key_expr() >= k)
    rng = np.random.default_rng(seed)
    future = future.with_columns(pl.Series(st, rng.normal(500, 100, future.height)) for st in STATS)
    future = future.sample(fraction=0.5, seed=seed)  # delete some rows
    fake = past.tail(30).with_columns(pl.lit(season + 1, pl.Int32).alias("season"), *[pl.lit(99.0).alias(st) for st in STATS])
    return pl.concat([past, future, fake], how="diagonal_relaxed")


def test_as_of_is_strictly_before():
    df = synthetic_games()
    cut = as_of(df, 2021, 5)
    assert cut.select(key_expr().max()).item() < week_key(2021, 5)
    assert cut.filter((pl.col("season") == 2021) & (pl.col("week") == 4)).height > 0


@pytest.mark.parametrize("season,week", [(2020, 2), (2020, 10), (2021, 1), (2021, 9), (2021, 17)])
def test_features_unchanged_by_future_perturbation(season, week):
    df = synthetic_games()
    fn = averages_state()
    a = build_point_in_time(df, [(season, week)], fn).sort("player_id")
    b = build_point_in_time(corrupt_future(df, season, week), [(season, week)], fn).sort("player_id")
    assert a.height > 0
    assert a.equals(b)


def test_guard_rejects_a_feature_fn_that_smuggles_future_rows():
    """Even a feature_fn that reaches outside its argument for data can't attach it under a later week.
    The output is always stamped with the target week, and duplicate entities raise an error."""
    df = synthetic_games()

    def bad_fn(hist, season, week):
        return pl.concat([hist.select("player_id"), hist.select("player_id")])

    with pytest.raises(ValueError):
        build_point_in_time(df, [(2021, 5)], bad_fn)


def test_leakage_error_when_history_contains_target(monkeypatch):
    import src.features.asof as asof_mod

    df = synthetic_games()
    monkeypatch.setattr(asof_mod, "as_of", lambda d, s, w: d)  # simulate a broken filter
    with pytest.raises(LeakageError):
        asof_mod.build_point_in_time(df, [(2021, 5)], averages_state())


class SpyModel(StatModel):
    name = "spy"

    def __init__(self):
        self.calls = []

    def fit(self, train):
        self._max_train = train.select(key_expr().max()).item() if train.height else None
        return self

    def predict_stats(self, test):
        k = test.select(key_expr().max()).item()
        assert test.select(key_expr().min()).item() == k, "test must be a single week"
        self.calls.append((self._max_train, k))
        return pl.DataFrame({st: [0.0] * test.height for st in STATS})


def test_walk_forward_trains_only_on_past():
    df = synthetic_games()
    targets = [(2021, w) for w in range(1, 18)]
    from src.eval.backtest import make_dataset
    data = make_dataset(df.with_columns(pl.lit("BBB").alias("opponent"),
                                        pl.col("player_id").alias("player_name")), targets)
    spy = SpyModel()
    walk_forward(data, [spy], targets)
    assert len(spy.calls) == len(targets)
    for max_train, k in spy.calls:
        assert max_train is None or max_train < k


@pytest.mark.skipif(not DB_PATH.exists(), reason="database not built")
def test_real_data_perturbation():
    from src.features.data import player_games

    pg = player_games()
    fn = averages_state()
    for season, week in [(2022, 1), (2024, 9)]:
        a = build_point_in_time(pg, [(season, week)], fn).sort("player_id")
        b = build_point_in_time(corrupt_future(pg, season, week), [(season, week)], fn).sort("player_id")
        assert a.equals(b)
