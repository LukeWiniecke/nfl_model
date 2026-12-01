"""Per-game team trend data for the dashboard's Matchup & trends tab.

Display-only: nothing here feeds the model. It is built from the cached
play-by-play and schedule files, so it needs no pipeline changes and works
for any played game, including the current season.

Opponent adjustment: a game's raw EPA/play is compared with how the
opponent performed in its OTHER games that season (leave-one-out season
average). Offense is compared with what the opponent's defense allowed
elsewhere; defense with what the opponent's offense produced elsewhere.
Positive adjusted offense / negative adjusted defense is good for the team.
The leave-one-out average uses the whole season, including games after the
one shown -- fine for looking back, and not a model feature.
"""

from __future__ import annotations

import polars as pl

from . import config
from .utils import standardize_team

# metric key -> (label, raw column, side, lower_is_better)
METRICS = {
    "off_epa": ("Offense EPA/play", "off_epa", "off", False),
    "off_pass_epa": ("Pass offense EPA/play", "off_pass_epa", "off", False),
    "off_rush_epa": ("Rush offense EPA/play", "off_rush_epa", "off", False),
    "def_epa": ("Defense EPA/play allowed", "def_epa", "def", True),
    "def_pass_epa": ("Pass defense EPA/play allowed", "def_pass_epa", "def", True),
    "def_rush_epa": ("Rush defense EPA/play allowed", "def_rush_epa", "def", True),
    # Situational rates, in percent. Display only: screened against the closing line and they add
    # nothing the line doesn't already price (docs/RESEARCH_LOG.md, "Later screens").
    "off_explosive": ("Explosive play rate, offense (%)", "off_explosive", "off", False),
    "off_sack": ("Sacks taken per dropback (%)", "off_sack", "off", True),
    "off_third": ("Third-down conversion, offense (%)", "off_third", "off", False),
    "off_rz_td": ("Red-zone TD rate, offense (%)", "off_rz_td", "off", False),
    "def_explosive": ("Explosive plays allowed (%)", "def_explosive", "def", True),
    "def_sack": ("Sacks per opponent dropback (%)", "def_sack", "def", False),
    "def_third": ("Third-down conversion allowed (%)", "def_third", "def", True),
    "def_rz_td": ("Red-zone TD rate allowed (%)", "def_rz_td", "def", True),
    "margin": ("Point margin", "margin", "off", False),
}
EPA_KEYS = ["off_epa", "off_pass_epa", "off_rush_epa", "def_epa", "def_pass_epa", "def_rush_epa"]
RATE_KEYS = ["off_explosive", "off_sack", "off_third", "off_rz_td", "def_explosive", "def_sack", "def_third", "def_rz_td"]
# Explosive = run of 10+ yards or pass of 20+. Sack rate = sacks / dropbacks. Third down = converted /
# attempted. Red zone = share of drives reaching the opponent 20 that end in the offense's touchdown.

# raw column on the opponent that a given column is measured against
_OPP_COUNTERPART = {
    "off_epa": "def_epa",
    "off_pass_epa": "def_pass_epa",
    "off_rush_epa": "def_rush_epa",
    "def_epa": "off_epa",
    "def_pass_epa": "off_pass_epa",
    "def_rush_epa": "off_rush_epa",
    **{f"off_{k}": f"def_{k}" for k in ("explosive", "sack", "third", "rz_td")},
    **{f"def_{k}": f"off_{k}" for k in ("explosive", "sack", "third", "rz_td")},
}
_RATE_COLS = ["yards_gained", "sack", "qb_dropback", "third_down_converted", "third_down_failed",
              "fixed_drive", "yardline_100", "touchdown", "td_team"]


def available_metrics(games: pl.DataFrame) -> list[str]:
    """Metric keys with data (the rate metrics need a pbp cache from 2026-12-01 or later)."""
    return [k for k in METRICS if k in games.columns and games[k].null_count() < games.height]


def _rate_stats(pbp: pl.DataFrame, plays: pl.DataFrame, side: str) -> pl.DataFrame:
    """Per game, per team: the four rates for its offense (side='posteam') or defense ('defteam')."""
    pre = "off" if side == "posteam" else "def"
    explosive = ((pl.col("rush") == 1) & (pl.col("yards_gained") >= 10)) | ((pl.col("pass") == 1) & (pl.col("yards_gained") >= 20))
    rates = plays.group_by(["game_id", side]).agg(
        (explosive.mean() * 100).alias(f"{pre}_explosive"),
        (pl.col("sack").sum() / pl.col("qb_dropback").sum() * 100).alias(f"{pre}_sack"),
        (pl.col("third_down_converted").sum()
         / (pl.col("third_down_converted").sum() + pl.col("third_down_failed").sum()) * 100).alias(f"{pre}_third"),
    )
    drives = pbp.filter(pl.col("posteam").is_not_null() & pl.col("fixed_drive").is_not_null()).group_by(
        ["game_id", "posteam", "defteam", "fixed_drive"]
    ).agg(
        (pl.col("yardline_100") <= 20).any().alias("_rz"),
        ((pl.col("touchdown") == 1) & (pl.col("td_team") == pl.col("posteam"))).any().alias("_td"),
    )
    rz = drives.filter(pl.col("_rz")).group_by(["game_id", side]).agg((pl.col("_td").mean() * 100).alias(f"{pre}_rz_td"))
    return rates.join(rz, on=["game_id", side], how="left").rename({side: "team"})


def _play_stats() -> pl.DataFrame:
    pbp = pl.read_parquet(config.RAW_DIR / "nflverse" / "pbp.parquet")
    plays = pbp.filter(pl.col("play_type").is_in(["run", "pass"]) & pl.col("epa").is_not_null())
    off = plays.group_by(["game_id", "posteam"]).agg(
        pl.col("epa").mean().alias("off_epa"),
        pl.col("epa").filter(pl.col("pass") == 1).mean().alias("off_pass_epa"),
        pl.col("epa").filter(pl.col("rush") == 1).mean().alias("off_rush_epa"),
    ).rename({"posteam": "team"})
    deff = plays.group_by(["game_id", "defteam"]).agg(
        pl.col("epa").mean().alias("def_epa"),
        pl.col("epa").filter(pl.col("pass") == 1).mean().alias("def_pass_epa"),
        pl.col("epa").filter(pl.col("rush") == 1).mean().alias("def_rush_epa"),
    ).rename({"defteam": "team"})
    out = off.join(deff, on=["game_id", "team"], how="inner")
    if all(c in pbp.columns for c in _RATE_COLS):
        for side in ("posteam", "defteam"):
            out = out.join(_rate_stats(pbp, plays, side), on=["game_id", "team"], how="left")
    else:
        out = out.with_columns(*[pl.lit(None, dtype=pl.Float64).alias(k) for k in RATE_KEYS])
    return out


def _schedule_long() -> pl.DataFrame:
    """One row per team per scheduled game, with coach and starting QB."""
    s = pl.read_parquet(config.RAW_DIR / "nflverse" / "schedules.parquet")
    for col in ("home_coach", "away_coach", "home_qb_name", "away_qb_name"):
        if col not in s.columns:
            s = s.with_columns(pl.lit(None, dtype=pl.String).alias(col))
    # Schedules still carry OAK/SD/STL; the play-by-play uses the current codes.
    s = s.with_columns(
        standardize_team(pl.col("home_team")).alias("home_team"),
        standardize_team(pl.col("away_team")).alias("away_team"),
    )
    frames = []
    for me, them, sign in (("home", "away", 1), ("away", "home", -1)):
        frames.append(
            s.select(
                "game_id", "season", "week", "game_type",
                pl.col("gameday").str.to_date().alias("gameday"),
                pl.col(f"{me}_team").alias("team"),
                pl.col(f"{them}_team").alias("opponent"),
                pl.lit(me == "home").alias("is_home"),
                pl.col(f"{me}_score").alias("points_for"),
                pl.col(f"{them}_score").alias("points_against"),
                pl.col(f"{me}_coach").alias("coach"),
                pl.col(f"{me}_qb_name").alias("qb"),
                (pl.col("spread_line") * sign).alias("spread_for_team"),
            )
        )
    return pl.concat(frames).with_columns((pl.col("points_for") - pl.col("points_against")).alias("margin"))


def team_game_trends() -> pl.DataFrame:
    """One row per team per PLAYED game: raw and opponent-adjusted stats."""
    long = _schedule_long().filter(pl.col("points_for").is_not_null() & (pl.col("season") >= config.FIRST_SEASON))
    long = long.join(_play_stats(), on=["game_id", "team"], how="left")

    # Leave-one-out season mean of every team's raw stats; the opponent's
    # version of it is what each game is compared against.
    raw = list(_OPP_COUNTERPART)
    loo = long.select(
        "game_id", "team", "season",
        *[pl.col(c) for c in raw],
    ).with_columns(
        *[
            # fill_null/is_not_null: a game with no value (e.g. no red-zone trips) leaves the rest intact
            ((pl.col(c).sum().over(["team", "season"]) - pl.col(c).fill_null(0))
             / (pl.col(c).count().over(["team", "season"]) - pl.col(c).is_not_null().cast(pl.Int64)).replace(0, None)
             ).alias(f"_loo_{c}")
            for c in raw
        ]
    ).select("game_id", "team", *[f"_loo_{c}" for c in raw])

    opp = loo.rename({"team": "opponent", **{f"_loo_{c}": f"_opp_{c}" for c in raw}})
    long = long.join(opp, on=["game_id", "opponent"], how="left")
    long = long.with_columns(
        *[
            (pl.col(c) - pl.col(f"_opp_{_OPP_COUNTERPART[c]}")).alias(f"{c}_adj")
            for c in raw
        ]
    ).with_columns(pl.col("margin").alias("margin_adj"))
    return long.sort(["team", "gameday"]).drop([c for c in long.columns if c.startswith("_opp_")])


def stints(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Consecutive runs of the same coach (or QB) for a team's games, with
    games and record. `df` must be one team's games, sorted by date."""
    d = df.filter(pl.col(col).is_not_null()).with_columns(
        (pl.col(col) != pl.col(col).shift(1)).fill_null(True).cum_sum().alias("_run")
    )
    return (
        d.group_by("_run", maintain_order=True)
        .agg(
            pl.col(col).first().alias(col),
            pl.col("gameday").first().alias("from"),
            pl.col("gameday").last().alias("to"),
            pl.len().alias("games"),
            (pl.col("margin") > 0).sum().alias("wins"),
            (pl.col("margin") < 0).sum().alias("losses"),
            pl.col("margin").mean().round(1).alias("avg_margin"),
        )
        .drop("_run")
    )
