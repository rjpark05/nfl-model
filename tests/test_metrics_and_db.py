import polars as pl
import pytest

from src.config import DB_PATH
from src.eval.metrics import position_week_metrics


def test_perfect_predictions():
    df = pl.DataFrame({
        "model": "m", "season": 2024, "week": 1, "fantasy_pos": "QB",
        "pred": [float(i) for i in range(30)], "actual": [float(i) for i in range(30)],
    })
    r = position_week_metrics(df).row(0, named=True)
    assert r["mae"] == 0 and r["spearman"] == pytest.approx(1.0) and r["top_n_hit"] == 1.0


def test_reversed_predictions_hit_nothing():
    df = pl.DataFrame({
        "model": "m", "season": 2024, "week": 1, "fantasy_pos": "TE",
        "pred": [float(-i) for i in range(30)], "actual": [float(i) for i in range(30)],
    })
    r = position_week_metrics(df).row(0, named=True)
    assert r["spearman"] == pytest.approx(-1.0) and r["top_n_hit"] == 0.0


@pytest.fixture(scope="module")
def con():
    import duckdb
    with duckdb.connect(str(DB_PATH), read_only=True) as c:
        yield c


@pytest.mark.skipif(not DB_PATH.exists(), reason="database not built")
class TestCoreTables:
    def test_player_game_unique(self, con):
        n, u = con.execute("select count(*), count(distinct (game_id, player_id)) from player_game").fetchone()
        assert n == u

    def test_team_game_unique_and_two_per_game(self, con):
        assert con.execute("select count(*) from (select game_id from team_game group by 1 having count(*) <> 2)").fetchone()[0] == 0

    def test_ppr_matches_nflverse(self, con):
        bad = con.execute("""select count(*) from player_game pg join raw_player_stats ps using (game_id, player_id)
                             where abs(pg.fp_ppr - ps.fantasy_points_ppr) > 0.05""").fetchone()[0]
        assert bad == 0

    def test_no_skill_stat_rows_dropped(self, con):
        lost = con.execute("""select count(*) from raw_player_stats ps
            where position in ('QB','RB','FB','WR','TE')
              and not exists (select 1 from player_game pg where pg.game_id = ps.game_id and pg.player_id = ps.player_id)
        """).fetchone()[0]
        assert lost == 0

    def test_implied_totals_sum_to_total(self, con):
        bad = con.execute("""select count(*) from team_game a join team_game b on a.game_id = b.game_id and a.team < b.team
                             where abs(a.implied_total + b.implied_total - a.total_line) > 1e-6""").fetchone()[0]
        assert bad == 0
