"""Predictions for games that haven't been played yet -- the "what does the
model think about next week" view. Everything else in this project backtests
completed history; this is the live counterpart, built for one purpose: to
be one input into a real betting decision, alongside your own judgment, not
a signal to follow blindly. It is explicitly NOT walk-forward validated --
there's no result yet to validate a future game against -- so it inherits
whatever skill (or lack of it) the Diagnostics tab already measured on
completed games, nothing more.

Probability recalibration follows the exact same per-model rule established
in backtesting.build_ml_bets: kept for ridge and the ensemble's moneyline
market, skipped for LightGBM's (see main.py / README for the measured
reason -- isotonic regression overfits LightGBM's raw probability
distribution in a way that manufactures spurious underdog edges).
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import polars as pl

from scipy.stats import norm

from . import config
from .probabilities import (
    ats_cover_probability_t,
    breakeven_probability,
    fit_calibrator,
    fit_dof_all_history,
    fit_edge_shrinkage_all_history,
    home_win_probability_t,
    market_moneyline_no_vig,
)
from .utils import get_logger

logger = get_logger(__name__)


def _live_ats_threshold(
    hist_ats_bets: pl.DataFrame, live: pd.DataFrame, hist_edge_col: str | None = None
) -> np.ndarray:
    """Live analogue of backtesting.adaptive_ats_threshold: the same
    shrinkage-and-vig derivation, but with one slope fit on ALL graded
    history rather than season-by-season (there is only one batch of upcoming
    games to apply it to). Without this the live board was selecting picks at
    the old fixed 1.5-point bar while the backtest that justified it now uses
    a derived one nearly 3x higher -- i.e. the thing being bet would not have
    been the thing that was validated.

    `hist_edge_col` names the historical edge column the slope is fit on, so
    the bar comes back on the same scale as the edge it will be compared
    against. The default reproduces the reported edge; the live board passes
    the selection edge (config.ATS_SELECT_ON_UNANCHORED)."""
    hist = hist_ats_bets.filter(
        pl.col("home_margin").is_not_null() & pl.col("spread_line").is_not_null()
    ).to_pandas()
    if hist_edge_col is not None and hist_edge_col in hist.columns:
        hist_edge = hist[hist_edge_col].to_numpy(dtype=float)
    else:
        hist_edge = (hist["predicted_margin"] - hist["spread_line"]).to_numpy()
    slope, sd = fit_edge_shrinkage_all_history(
        hist_edge,
        (hist["home_margin"] - hist["spread_line"]).to_numpy(),
    )
    if not np.isfinite(slope) or not np.isfinite(sd):
        return np.full(len(live), config.ATS_EDGE_THRESHOLD_POINTS)

    home_odds = live["home_spread_odds"].fillna(config.DEFAULT_SPREAD_ODDS).to_numpy()
    away_odds = live["away_spread_odds"].fillna(config.DEFAULT_SPREAD_ODDS).to_numpy()
    p_breakeven = np.maximum(breakeven_probability(home_odds), breakeven_probability(away_odds))
    return norm.ppf(p_breakeven) * sd / slope


def _calibrate_live(
    hist_bets: pl.DataFrame, raw_col: str, outcome_expr: pl.Expr, live_raw: np.ndarray,
    method: str | None = None,
) -> np.ndarray:
    """Fit one calibrator (probabilities.fit_calibrator, so the curve family
    follows config.CALIBRATION_METHOD exactly as the backtest's
    walk_forward_calibrate does) on ALL historical (raw prob, outcome) pairs
    -- no season-by-season split needed, since there's only one "current"
    bucket of upcoming games to apply it to -- and use it on the live raw
    probabilities. Falls back to the raw probability, unchanged, if there
    isn't enough historical data yet (config.MIN_CALIBRATION_GAMES).

    `method` overrides the family for one caller and defaults to None, i.e.
    config.CALIBRATION_METHOD, so every reported probability is unchanged. The
    moneyline SELECTION path passes config.ML_SELECT_CALIBRATION_METHOD, the
    same explicit isotonic pin backtesting.build_ml_bets uses."""
    hist = hist_bets.filter(pl.col(raw_col).is_not_null()).with_columns(outcome_expr.alias("_outcome"))
    hist = hist.filter(pl.col("_outcome").is_not_null()).to_pandas()
    if len(hist) < config.MIN_CALIBRATION_GAMES:
        return live_raw
    calibrate = fit_calibrator(
        hist[raw_col].to_numpy(dtype=float), hist["_outcome"].to_numpy(dtype=float), method=method
    )
    return calibrate(np.asarray(live_raw, dtype=float))


def build_upcoming_board(
    name: str, live: pd.DataFrame, hist_ats_bets: pl.DataFrame, hist_ml_bets: pl.DataFrame, calibrate_ml: bool
) -> pd.DataFrame:
    """`live` is one model's predict_upcoming_* output: game_id/market
    columns plus predicted_margin and predicted_std. Adds probabilities and
    edges only -- bet-side and Kelly stake are computed live in the
    dashboard from the sidebar's threshold/Kelly sliders, same as every
    other tab, so dragging those sliders updates this view too."""
    df = live.copy()

    # Student's-t instead of Normal, dof fit once on all history (see
    # probabilities.fit_t_dof_walk_forward's docstring for why: raw
    # probabilities were measurably overconfident, worst for LightGBM).
    dof = fit_dof_all_history(
        hist_ats_bets["home_margin"].to_numpy(), hist_ats_bets["predicted_margin"].to_numpy(),
        hist_ats_bets["predicted_std"].to_numpy(),
    )
    df["model_cover_prob_raw"] = ats_cover_probability_t(
        df["predicted_margin"].to_numpy(), df["spread_line"].to_numpy(), df["predicted_std"].to_numpy(), dof
    )
    df["model_cover_prob"] = _calibrate_live(
        hist_ats_bets, "model_cover_prob_raw", pl.col("home_margin") > pl.col("spread_line"),
        df["model_cover_prob_raw"].to_numpy(),
    )
    df["ats_edge"] = df["predicted_margin"] - df["spread_line"]

    df["model_home_prob_raw"] = home_win_probability_t(df["predicted_margin"].to_numpy(), df["predicted_std"].to_numpy(), dof)
    if calibrate_ml:
        df["model_home_prob"] = _calibrate_live(
            hist_ml_bets, "model_home_prob_raw", pl.col("home_margin") > 0, df["model_home_prob_raw"].to_numpy()
        )
    else:
        df["model_home_prob"] = df["model_home_prob_raw"]
    market_home_prob, _ = market_moneyline_no_vig(df["home_moneyline"].to_numpy(), df["away_moneyline"].to_numpy())
    df["market_home_prob_no_vig"] = market_home_prob
    df["ml_edge"] = df["model_home_prob"] - df["market_home_prob_no_vig"]

    # Moneyline analogue of the ATS split below, mirroring
    # backtesting.build_ml_bets exactly: the DISPLAYED ml_edge comes from the
    # market-anchored, calibrated probability above, while ml_qualifies is
    # decided on the LEGACY probability -- legacy margin, the live legacy std
    # (predicted_std_unanchored), a dof fit from that same legacy triple, and
    # an isotonic live calibrator -- against the same unchanged bar. See
    # config.ML_MARKET_MODE for why the moneyline selector is frozen rather
    # than rescaled or retuned.
    ml_select_legacy = (
        config.ML_MARKET_MODE == "legacy_selection"
        and "predicted_margin_unanchored" in df.columns
        and "predicted_std_unanchored" in df.columns
        # Every historical column the legacy path below reads. A parquet
        # written by an older run has none of them; fall through to the
        # reported edge rather than half-build the selector.
        and all(
            c in hist_ml_bets.columns
            for c in ("model_home_prob_select_raw", "predicted_margin_unanchored", "predicted_std_unanchored")
        )
    )
    if config.ML_MARKET_MODE == "legacy_selection" and not ml_select_legacy:
        # Silent fall-through here would put the live board back on the
        # anchored edge -- the rejected regime that places almost no
        # moneyline bets -- while every label still said "legacy_selection".
        # The backtest logs its split; this is the live counterpart.
        logger.warning(
            f"[{name}] ML_MARKET_MODE is 'legacy_selection' but the legacy columns are missing "
            "(stale outputs/backtests, or a model with no anchored ensemble); selecting the "
            "moneyline on the REPORTED anchored edge instead, which is not the validated book. "
            "Rerun main.py to regenerate the backtest tables."
        )
    if ml_select_legacy:
        dof_select = fit_dof_all_history(
            hist_ml_bets["home_margin"].to_numpy(),
            hist_ml_bets["predicted_margin_unanchored"].to_numpy(),
            hist_ml_bets["predicted_std_unanchored"].to_numpy(),
        )
        df["model_home_prob_select_raw"] = home_win_probability_t(
            df["predicted_margin_unanchored"].to_numpy(),
            df["predicted_std_unanchored"].to_numpy(),
            dof_select,
        )
        if calibrate_ml:
            df["model_home_prob_select"] = _calibrate_live(
                hist_ml_bets, "model_home_prob_select_raw", pl.col("home_margin") > 0,
                df["model_home_prob_select_raw"].to_numpy(),
                method=config.ML_SELECT_CALIBRATION_METHOD,
            )
        else:
            df["model_home_prob_select"] = df["model_home_prob_select_raw"]
        df["ml_edge_select"] = df["model_home_prob_select"] - df["market_home_prob_no_vig"]
    else:
        df["model_home_prob_select_raw"] = df["model_home_prob_raw"]
        df["model_home_prob_select"] = df["model_home_prob"]
        df["ml_edge_select"] = df["ml_edge"]

    # Selection rules, carried over from the backtest so the live board and
    # the validated backtest agree on what counts as a pick -- including the
    # split between the REPORTED edge (market-anchored, shown on the board)
    # and the edge bets are SELECTED on (unanchored, the scale the thresholds
    # were validated on). See config.ATS_SELECT_ON_UNANCHORED and
    # backtesting.build_ats_bets, which this mirrors exactly.
    select_unanchored = (
        config.ATS_SELECT_ON_UNANCHORED
        and "predicted_margin_unanchored" in df.columns
        and "ats_edge_select" in hist_ats_bets.columns
    )
    if select_unanchored:
        df["ats_edge_select"] = df["predicted_margin_unanchored"] - df["spread_line"]
    else:
        df["ats_edge_select"] = df["ats_edge"]

    if config.USE_ADAPTIVE_THRESHOLDS:
        df["ats_threshold_used"] = _live_ats_threshold(hist_ats_bets, df)
        df["ats_select_threshold_used"] = (
            _live_ats_threshold(hist_ats_bets, df, "ats_edge_select")
            if select_unanchored else df["ats_threshold_used"]
        )
    else:
        df["ats_threshold_used"] = config.ATS_EDGE_THRESHOLD_POINTS
        df["ats_select_threshold_used"] = config.ATS_EDGE_THRESHOLD_POINTS
    df["ats_qualifies"] = df["ats_edge_select"].abs() > df["ats_select_threshold_used"]
    df["ats_edge_shrunk"] = df["ats_edge"] * _live_shrinkage_slope(hist_ats_bets)

    df["ml_threshold_used"] = config.ML_EDGE_THRESHOLD_PROB
    # The bar actually applied, stored for symmetry with
    # ats_select_threshold_used and with the backtest's column of the same
    # name, so a board row carries the number it was selected under.
    df["ml_select_threshold_used"] = config.ML_EDGE_THRESHOLD_PROB
    ml_side = np.where(
        df["ml_edge_select"] > config.ML_EDGE_THRESHOLD_PROB, "home",
        np.where(df["ml_edge_select"] < -config.ML_EDGE_THRESHOLD_PROB, "away", "none"),
    )
    if config.ML_UNDERDOG_ONLY:
        favorite_side = np.where(df["spread_line"].to_numpy() > 0, "home", "away")
        ml_side = np.where(ml_side == favorite_side, "none", ml_side)
    df["ml_qualifies"] = ml_side != "none"

    df["model"] = name
    return df


def _live_shrinkage_slope(hist_ats_bets: pl.DataFrame) -> float:
    hist = hist_ats_bets.filter(
        pl.col("home_margin").is_not_null() & pl.col("spread_line").is_not_null()
    ).to_pandas()
    slope, _ = fit_edge_shrinkage_all_history(
        (hist["predicted_margin"] - hist["spread_line"]).to_numpy(),
        (hist["home_margin"] - hist["spread_line"]).to_numpy(),
    )
    return slope if np.isfinite(slope) else float("nan")


def build_all_boards(
    live_by_model: dict[str, pd.DataFrame | None], calibrate_ml_by_model: dict[str, bool]
) -> pd.DataFrame | None:
    """Read each model's own historical bets (for calibration) and assemble
    one combined upcoming-picks table across all models with data."""
    boards = []
    for name, live in live_by_model.items():
        if live is None or live.empty:
            continue
        hist_ats = pl.read_parquet(config.BACKTESTS_DIR / f"{name}_ats_bets.parquet")
        hist_ml = pl.read_parquet(config.BACKTESTS_DIR / f"{name}_ml_bets.parquet")
        boards.append(build_upcoming_board(name, live, hist_ats, hist_ml, calibrate_ml_by_model[name]))

    if not boards:
        return None
    return pd.concat(boards, ignore_index=True)


def merge_total_predictions(upcoming: pd.DataFrame, live_total_by_model: dict[str, pd.DataFrame | None]) -> pd.DataFrame:
    """Attach each model's live TOTALS prediction (predicted_total) onto the
    upcoming ATS/ML board, purely as a display value for a derived predicted
    score (predicted_home_score/predicted_away_score = (total +/- margin)/2)
    -- no totals edge/threshold/betting logic here, that's a separate,
    bigger decision pending evidence the totals model is worth it (see
    README's "Totals -- phase 1" section)."""
    frames = []
    for name, live_total in live_total_by_model.items():
        if live_total is None or live_total.empty:
            continue
        frames.append(live_total[["game_id", "predicted_total"]].assign(model=name))
    if not frames:
        return upcoming
    total_preds = pd.concat(frames, ignore_index=True)
    return upcoming.merge(total_preds, on=["game_id", "model"], how="left")


def _before_kickoff(upcoming: pd.DataFrame) -> pd.DataFrame:
    """Drop games that have already kicked off. The track record grades the LATEST snapshot per
    game, and the pipeline now also runs on game days (main.py --news), so a snapshot taken after
    kickoff (a game in progress has no result yet and still looks 'upcoming') must never become
    the graded pick. Kickoff = schedule gameday + gametime (US Eastern); unknown kickoff is kept."""
    try:
        s = pl.read_parquet(config.RAW_DIR / "nflverse" / "schedules.parquet").select("game_id", "gameday", "gametime").to_pandas()
    except Exception:
        return upcoming
    ko = pd.to_datetime(s.gameday + " " + s.gametime.fillna("00:00"), errors="coerce")
    ko = ko.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    kickoff = upcoming.game_id.map(dict(zip(s.game_id, ko)))
    return upcoming[kickoff.isna() | (kickoff > pd.Timestamp.now(tz="UTC"))]


def append_to_picks_log(upcoming: pd.DataFrame, log_path=None) -> int:
    """Append this run's upcoming picks to a persistent, append-only log,
    instead of upcoming_picks.parquet's overwrite-every-run behavior. Once
    this week's games are played and the pipeline reruns for next week, the
    live board moves on -- without this, there'd be no record of what the
    model actually said BEFORE a game, only what the walk-forward backtest
    recomputes for it after the fact (using whatever model state existed
    whenever the pipeline was next rerun, not necessarily what was on
    screen the week of). Every call appends a new timestamped snapshot
    rather than deduplicating -- deliberately: if the model's read on a game
    changes over the week (a new injury designation, a line move), that's
    a real and interesting thing to have on record, not noise to collapse
    away. Returns the number of rows appended.
    """
    path = log_path or config.PICKS_LOG_PATH
    snapshot = _before_kickoff(upcoming.copy())
    if snapshot.empty:
        return 0
    snapshot["logged_at"] = datetime.now(timezone.utc).isoformat()

    if path.exists():
        existing = pl.read_parquet(path)
        combined = pl.concat([existing, pl.from_pandas(snapshot)], how="diagonal_relaxed")
    else:
        combined = pl.from_pandas(snapshot)

    combined.write_parquet(path)
    return len(snapshot)
