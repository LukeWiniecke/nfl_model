"""In-game quarterback availability from nflverse play text (public data).

nflverse play descriptions report in-game injuries as "TEAM-##-F.Name was injured during the play."
(consistent since 2010). For every play and both teams this module derives, using only plays BEFORE
it (so the same flags can be computed live from play-by-play text):

    qb_out     the team's starting QB (passer on its first dropback of the game) was reported injured
               and has not dropped back since
    backup_in  the team's most recent dropback was by someone other than its starter (injury,
               benching, or an injury the text missed)

    flags() -> DataFrame game_id, play_id, home_qb_out, away_qb_out, home_backup_in, away_backup_in
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT / "data/raw/nflverse/pbp_text.parquet"
COLS = ["game_id", "play_id", "season", "week", "home_team", "away_team", "posteam", "desc", "passer_player_name",
        "passer_player_id", "qb_dropback"]
INJ = re.compile(r"\b([A-Z]{2,3})-(\d+)-([A-Z][\w'.-]*\.[\w'.-]+(?: [A-Z][\w'.-]+)?) was injured")


def _text(force: bool = False) -> pd.DataFrame:
    if TEXT.exists() and not force:
        return pd.read_parquet(TEXT)
    import nflreadpy as nfl
    from src.data_ingestion import SEASONS   # same seasons as the live state table (live/states.py)
    frames = []
    for s in SEASONS:
        try:
            frames.append(nfl.load_pbp(seasons=[s]).select(COLS))
        except Exception:
            if s < SEASONS[-1]:   # a past season always exists: a download failure must not drop it
                raise
    t = pl.concat(frames, how="vertical_relaxed")
    TEXT.parent.mkdir(parents=True, exist_ok=True)
    t.write_parquet(TEXT)
    return t.to_pandas()


def _jersey(desc: str, name: str) -> str | None:
    m = re.search(r"\b(\d+)-" + re.escape(name) + r"\b", desc or "")
    return m.group(1) if m else None


def flags(force: bool = False) -> pd.DataFrame:
    t = _text(force).sort_values(["game_id", "play_id"]).reset_index(drop=True)
    drop = t.qb_dropback.fillna(0).eq(1) & t.passer_player_name.notna() & t.posteam.notna()
    # starter = passer on each team's first dropback of the game, with his jersey from that play's text
    first = t[drop].groupby(["game_id", "posteam"]).head(1)
    starter = {(g, tm): (n, _jersey(d, n)) for g, tm, n, d in zip(first.game_id, first.posteam, first.passer_player_name, first.desc)}

    rows = []
    for gid, g in t.groupby("game_id", sort=False):
        home, away = g.home_team.iat[0], g.away_team.iat[0]
        state = {tm: {"out": False, "backup": False} for tm in (home, away)}
        for r in g.itertuples(index=False):
            # flags as of BEFORE this play
            rows.append((gid, r.play_id, state[home]["out"], state[away]["out"], state[home]["backup"], state[away]["backup"]))
            # update with what this play reveals
            if r.posteam in state and r.qb_dropback == 1 and isinstance(r.passer_player_name, str):
                st_name = starter.get((gid, r.posteam), (None, None))[0]
                is_starter = r.passer_player_name == st_name
                state[r.posteam]["backup"] = not is_starter
                if is_starter:
                    state[r.posteam]["out"] = False   # he is back
            for tm, num, name in INJ.findall(r.desc or ""):
                if tm in state:
                    st_name, st_num = starter.get((gid, tm), (None, None))
                    if st_name and (name == st_name or (st_num and num == st_num)):
                        state[tm]["out"] = True
    f = pd.DataFrame(rows, columns=["game_id", "play_id", "home_qb_out", "away_qb_out", "home_backup_in", "away_backup_in"])
    for c in f.columns[2:]:
        f[c] = f[c].astype(float)
    return f


if __name__ == "__main__":
    f = flags(force="--refresh" in __import__("sys").argv)
    g = f.groupby("game_id")[["home_qb_out", "away_qb_out", "home_backup_in", "away_backup_in"]].max()
    print(f"{len(f):,} plays, {len(g):,} games; games with a starting QB reported injured and out: "
          f"{int((g.home_qb_out + g.away_qb_out > 0).sum())}; with a backup taking dropbacks: "
          f"{int((g.home_backup_in + g.away_backup_in > 0).sum())}")
