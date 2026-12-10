"""The single definition of fantasy scoring and of the stat line we project.

build_db generates its SQL from these weights, and projections are scored with the same weights,
so actual and projected points always use one formula.
"""
from __future__ import annotations

import polars as pl

# Stats we project for each player-game, grouped for display. Projections are stat lines;
# fantasy points are always derived from them, never projected directly.
PROJECTED_STATS: dict[str, tuple[str, ...]] = {
    "passing": ("attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions"),
    "rushing": ("carries", "rushing_yards", "rushing_tds"),
    "receiving": ("targets", "receptions", "receiving_yards", "receiving_tds"),
    "misc": ("fumbles_lost", "two_pt_conversions"),
}
STATS: tuple[str, ...] = tuple(s for group in PROJECTED_STATS.values() for s in group)

# Points per unit, shared by every format. special_teams_tds count in actual points but aren't projected (too rare).
BASE_WEIGHTS: dict[str, float] = {
    "passing_yards": 0.04,
    "passing_tds": 4.0,
    "passing_interceptions": -2.0,
    "rushing_yards": 0.1,
    "rushing_tds": 6.0,
    "receiving_yards": 0.1,
    "receiving_tds": 6.0,
    "two_pt_conversions": 2.0,
    "fumbles_lost": -2.0,
    "special_teams_tds": 6.0,
}
RECEPTION_POINTS: dict[str, float] = {"std": 0.0, "half_ppr": 0.5, "ppr": 1.0}
FORMATS = tuple(RECEPTION_POINTS)
DEFAULT_FORMAT = "half_ppr"


def weights(fmt: str = DEFAULT_FORMAT) -> dict[str, float]:
    return {**BASE_WEIGHTS, "receptions": RECEPTION_POINTS[fmt]}


def fantasy_points(fmt: str = DEFAULT_FORMAT, prefix: str = "", projected: bool = False) -> pl.Expr:
    """Polars expression for points from columns named <prefix><stat>.
    projected=True leaves out special_teams_tds, which a projected stat line doesn't carry."""
    return pl.sum_horizontal(
        pl.col(f"{prefix}{s}").fill_null(0) * w
        for s, w in weights(fmt).items()
        if w and not (projected and s == "special_teams_tds")
    )


def fantasy_points_sql(fmt: str) -> str:
    """SQL expression over player_game columns (used by build_db)."""
    return " + ".join(f"{w} * coalesce({s}, 0)" for s, w in weights(fmt).items() if w)
