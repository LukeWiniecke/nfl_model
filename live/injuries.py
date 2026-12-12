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


# ---------------------------------------------------------------------------------------------
# Live: backup-QB warning for the Live tab. DISPLAY ONLY -- not part of the model's number, because
# it did not clear the held-out bar (STATUS.md): fit on 1999-2016, tested forward on 2017-25 it
# pointed the right way in every check (Brier on affected plays 0.0977 -> 0.0965) but the CI
# included zero.
# ---------------------------------------------------------------------------------------------

K_QB = 1.84        # logit shift per EPA/attempt of starter-minus-backup gap (fit on 1999-2016 only)
REPL_EPA = -0.076  # EPA/attempt of QBs in their first 100 career attempts (pre-2017): backup with no history
SHRINK_ATT = 150.0  # attempts of replacement-level prior mixed into each QB's own average
VALUES = ROOT / "data/live/qb_values.parquet"
SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"
ESPN_TO_NFLVERSE = {"WSH": "WAS", "LAR": "LA", "ARZ": "ARI"}
PASSER = re.compile(r"(?:^|\) )([A-Z][\w'.-]*\.[A-Za-z][\w'.-]*(?: (?:Jr|Sr|II|III|IV)\.?)?) (?:pass|sacked|scrambles)\b")
INJURED = re.compile(r"\b[A-Z]{2,3}-(?:\d+-)?([A-Z][\w'.-]*\.[\w'.-]+) was injured")
RETURNED = re.compile(r"\b[A-Z]{2,3}-(?:\d+-)?([A-Z][\w'.-]*\.[\w'.-]+) has returned")


def qb_values(save: bool = True) -> pd.DataFrame:
    """Each QB's value entering his next game: attempts-weighted EWMA (half-life 9 games) of EPA per
    attempt over all his games so far, shrunk toward replacement level. Keyed by nflverse short name
    (as in play text, e.g. 'J.Allen') and latest team. Rebuilt by the weekly refresh."""
    ps = pl.read_parquet(ROOT / "data/raw/nflverse/player_stats.parquet").to_pandas()
    ps = ps[ps.attempts > 0].sort_values(["player_id", "season", "week"])
    g = ps.groupby("player_id")
    last = pd.DataFrame({
        "epa": g.passing_epa.apply(lambda s: s.ewm(halflife=9).mean().iloc[-1]),
        "att": g.attempts.apply(lambda s: s.ewm(halflife=9).mean().iloc[-1]),
        "n": g.attempts.sum(), "season": g.season.last(), "week": g.week.last()})
    w = last.n.clip(upper=600) / (last.n.clip(upper=600) + SHRINK_ATT)
    last["value"] = w * (last.epa / last.att) + (1 - w) * REPL_EPA
    t = _text()
    names = (t[t.passer_player_id.notna()].sort_values(["season", "week"])
             .groupby("passer_player_id")[["passer_player_name", "posteam"]].last())
    out = last.join(names, how="inner").reset_index().rename(
        columns={"index": "player_id", "passer_player_name": "name", "posteam": "team"})
    out = out[["player_id", "name", "team", "value", "n", "season", "week"]]
    if save:
        VALUES.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(VALUES, index=False)
    return out


def _value_of(vals: pd.DataFrame, name: str | None, team: str) -> float:
    if not name:
        return REPL_EPA
    hit = vals[vals.name == name]
    if len(hit) > 1:
        same = hit[hit.team == ESPN_TO_NFLVERSE.get(team, team)]
        hit = same if len(same) else hit.sort_values(["season", "week"]).tail(1)
    return float(hit.value.iat[0]) if len(hit) else REPL_EPA


def fetch_summary(event_id: str) -> dict:
    import requests
    r = requests.get(SUMMARY_URL, params={"event": event_id}, timeout=10)
    r.raise_for_status()
    return r.json()


def qb_status(summary: dict) -> dict:
    """ESPN game summary -> {team abbreviation: {starter, current, out, backup_in}} from the plays so
    far. Starter = passer on the team's first dropback; out = starter reported injured and has not
    dropped back (or been reported back) since; backup_in = someone else took the latest dropback."""
    comps = summary.get("header", {}).get("competitions", [{}])[0].get("competitors", [])
    abbr = {c["team"]["id"]: c["team"]["abbreviation"] for c in comps if "team" in c}
    drives = summary.get("drives", {})
    plays = [p for d in drives.get("previous", []) for p in d.get("plays", [])]
    plays += drives.get("current", {}).get("plays", []) if isinstance(drives.get("current"), dict) else []
    plays = sorted({p["id"]: p for p in plays}.values(), key=lambda p: int(p.get("sequenceNumber", 0)))
    st = {a: {"starter": None, "current": None, "out": False, "backup_in": False} for a in abbr.values()}
    for p in plays:
        text = p.get("text", "") or ""
        team = abbr.get(str(p.get("start", {}).get("team", {}).get("id", "")))
        m = PASSER.search(text)
        if team in st and m and "No Play" not in text:
            s = st[team]
            s["starter"] = s["starter"] or m.group(1)
            s["current"] = m.group(1)
            s["backup_in"] = s["current"] != s["starter"]
            if s["current"] == s["starter"]:
                s["out"] = False
        for name in INJURED.findall(text):
            for s in st.values():
                if s["starter"] and name == s["starter"]:
                    s["out"] = True
        for name in RETURNED.findall(text):
            for s in st.values():
                if s["starter"] and name == s["starter"]:
                    s["out"] = False
    return st


def qb_warnings(summary: dict, p_home: float, home: str, away: str, vals: pd.DataFrame | None = None) -> list[dict]:
    """One entry per team whose starting QB is out or replaced: names, quality gap and the estimated
    change to that team's win probability (display only; see K_QB)."""
    if vals is None:
        vals = pd.read_parquet(VALUES) if VALUES.exists() else qb_values()
    out = []
    for team, s in qb_status(summary).items():
        if not (s["out"] or s["backup_in"]) or not s["starter"]:
            continue
        backup = s["current"] if s["backup_in"] else None      # injured but no backup dropback yet: unknown
        gap = _value_of(vals, s["starter"], team) - _value_of(vals, backup, team)
        p_team = p_home if team == home else 1 - p_home
        z = np.log(np.clip(p_team, 1e-4, 1 - 1e-4) / (1 - np.clip(p_team, 1e-4, 1 - 1e-4))) - K_QB * gap
        out.append({"team": team, "starter": s["starter"], "backup": backup, "injured": s["out"], "gap": gap,
                    "p_team": p_team, "p_adj": float(1 / (1 + np.exp(-z)))})
    return out


if __name__ == "__main__":
    import sys
    if "--values" in sys.argv:
        v = qb_values()
        print(f"saved {VALUES}: {len(v)} QBs")
        sys.exit()
    f = flags(force="--refresh" in sys.argv)
    g = f.groupby("game_id")[["home_qb_out", "away_qb_out", "home_backup_in", "away_backup_in"]].max()
    print(f"{len(f):,} plays, {len(g):,} games; games with a starting QB reported injured and out: "
          f"{int((g.home_qb_out + g.away_qb_out > 0).sum())}; with a backup taking dropbacks: "
          f"{int((g.home_backup_in + g.away_backup_in > 0).sum())}")
