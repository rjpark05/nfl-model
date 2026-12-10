import datetime as dt

import polars as pl
import pytest

from src.config import DB_PATH
from src.scoring import FORMATS, STATS, fantasy_points, weights


def test_reception_points_by_format():
    assert [weights(f)["receptions"] for f in ("std", "half_ppr", "ppr")] == [0.0, 0.5, 1.0]


def test_projected_points_from_stat_line():
    line = {s: 0.0 for s in STATS} | {"receptions": 6, "receiving_yards": 80, "receiving_tds": 1, "fumbles_lost": 1}
    df = pl.DataFrame([line])
    # 8 yards-points + 6 TD - 2 fumble = 12, plus receptions
    got = df.select(*[fantasy_points(f, projected=True).alias(f) for f in FORMATS]).row(0, named=True)
    assert got == {"std": pytest.approx(12.0), "half_ppr": pytest.approx(15.0), "ppr": pytest.approx(18.0)}


@pytest.mark.skipif(not DB_PATH.exists(), reason="database not built")
def test_python_scoring_matches_database():
    from src.features.data import query
    pg = query("select * from player_game where season = 2024")
    for f in FORMATS:
        diff = pg.select((fantasy_points(f) - pl.col(f"fp_{f}")).abs().max()).item()
        assert diff < 1e-9, f


def test_log_is_never_silently_overwritten(tmp_path, monkeypatch):
    import src.predict.weekly as w
    monkeypatch.setattr(w, "log_path", lambda s, wk: tmp_path / f"{s}_wk{wk:02d}.parquet")
    df = pl.DataFrame({"game_id": ["g"], "pre_kickoff": [True], "logged_at": [dt.datetime.now(dt.timezone.utc)]})
    w.write_log(df, 2026, 14)
    with pytest.raises(FileExistsError):
        w.write_log(df, 2026, 14)
    w.write_log(df, 2026, 14, force=True)
