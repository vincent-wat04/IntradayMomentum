"""MC2: arbitrage-free 0DTE surface and continuous/jump path mixture.

Implements docs/PREREG_0DTE_SURFACE_PATH_MIXTURE.md without threshold or
model selection.  The empirical residual mixture is enumerated exactly, so the
physical-distribution results do not depend on a Monte-Carlo seed.
"""
from __future__ import annotations

import hashlib
import os
import sys
import warnings
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
warnings.filterwarnings("ignore", message="'C' was deprecated.*", category=FutureWarning)

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from etft.intraday.bars import load_bars

TAB = REPO / "outputs" / "tables"
DOC = REPO / "docs" / "REPORT_0DTE_SURFACE_PATH_MIXTURE.md"
ROOT = Path(os.environ["ETFT_DATA"]) / "raw" / "thetadata" / "QQQ0DTE"
PREREG = REPO / "docs" / "PREREG_0DTE_SURFACE_PATH_MIXTURE.md"
PREFIX = "thetadata_v5_surface_path_mixture"
FEATURES = [
    "side", "remaining_fraction", "log_har_rvon", "rvm_ratio", "b30_n",
    "s3_entry", "k_side", "gap_n", "dur_rate",
]
MC1_FEATURES = ["sigma14", "s3_entry", "b30_n", "r30_n", "dur_rate", "entry_min"]
U61 = np.linspace(0.0, 1.0, 61)


def fixed_block_indices(n: int, block: int, nboot: int, seed: int = 0) -> np.ndarray:
    """Repository-standard fixed-length block bootstrap indices."""
    if n < block:
        raise ValueError("fixed block bootstrap requires n >= block")
    rng = np.random.default_rng(seed)
    out = np.empty((nboot, n), dtype=int)
    n_blocks = int(np.ceil(n / block))
    for i in range(nboot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        out[i] = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return out


def ny_timestamp(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("America/New_York") if t.tzinfo is None else t.tz_convert("America/New_York")


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x, kind="mergesort")
    xx, ww = np.asarray(x, float)[order], np.asarray(w, float)[order]
    cdf = np.cumsum(ww)
    return float(xx[np.searchsorted(cdf, q * cdf[-1], side="left")])


def weighted_crps(x: np.ndarray, w: np.ndarray, observed: float) -> float:
    """CRPS of a normalized weighted empirical distribution in O(n log n)."""
    order = np.argsort(x, kind="mergesort")
    xx = np.asarray(x, float)[order]
    ww = np.asarray(w, float)[order]
    ww = ww / ww.sum()
    first = float(np.sum(ww * np.abs(xx - observed)))
    # sum_{i,j} w_i w_j |x_i-x_j| / 2 = sum_i w_i(x_i W_<i-XW_<i)
    cw = np.cumsum(ww) - ww
    cwx = np.cumsum(ww * xx) - ww * xx
    pair_half = float(np.sum(ww * (xx * cw - cwx)))
    return first - pair_half


def distribution_metrics(
    terminal: np.ndarray,
    weights: np.ndarray,
    observed: float,
    crossing: np.ndarray,
    observed_crossing: float,
    mfe: np.ndarray | None = None,
    mae: np.ndarray | None = None,
    observed_mfe: float | None = None,
    observed_mae: float | None = None,
) -> dict[str, float]:
    weights = np.asarray(weights, float)
    weights = weights / weights.sum()
    terminal = np.asarray(terminal, float)
    q05, q10, q90, q95 = [weighted_quantile(terminal, weights, q) for q in (.05, .10, .90, .95)]
    pit = float(weights[terminal < observed].sum() + .5 * weights[terminal == observed].sum())
    p_cross = float(weights[np.asarray(crossing, bool)].sum())
    out = {
        "crps": weighted_crps(terminal, weights, observed),
        "cover80": float(q10 <= observed <= q90),
        "cover90": float(q05 <= observed <= q95),
        "pit": pit,
        "p_cross": p_cross,
        "cross_brier": float((p_cross - observed_crossing) ** 2),
        "terminal_mean": float(np.sum(weights * terminal)),
        "terminal_q05": q05,
        "terminal_q10": q10,
        "terminal_q90": q90,
        "terminal_q95": q95,
    }
    if mfe is not None and mae is not None:
        for label, values, actual in (("mfe", mfe, observed_mfe), ("mae", mae, observed_mae)):
            values = np.asarray(values, float)
            a05, a10, a90, a95 = [weighted_quantile(values, weights, q) for q in (.05, .10, .90, .95)]
            out[f"{label}_mean"] = float(np.sum(weights * values))
            out[f"{label}_cover80"] = float(a10 <= float(actual) <= a90)
            out[f"{label}_cover90"] = float(a05 <= float(actual) <= a95)
    return out


def build_path_panel(manifest: pd.DataFrame, bars) -> tuple[pd.DataFrame, dict[str, int]]:
    """Create causal features, outcomes, jump labels, and 61-point bridges."""
    columns = list(bars.c.columns)
    end_idx = columns.index("15:50")
    rows: list[dict] = []
    rejected: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for r in manifest.sort_values(["day", "entry_quote_time"]).itertuples(index=False):
        day = pd.Timestamp(r.day).normalize()
        hm = pd.Timestamp(r.entry_quote_time).strftime("%H:%M")
        if day not in bars.days:
            reject("missing_bar_day"); continue
        if hm not in columns:
            reject("missing_entry_minute"); continue
        if int(bars.last_idx.loc[day]) < end_idx:
            reject("session_ends_before_1550"); continue
        entry = float(r.entry_price)
        if not np.isfinite(entry) or entry <= 0:
            reject("invalid_entry_price"); continue
        k = columns.index(hm)
        closes = bars.c.loc[day, columns[k:end_idx + 1]].to_numpy(float)
        levels = np.r_[entry, closes]
        if len(levels) < 6 or np.any(~np.isfinite(levels)) or np.any(levels <= 0):
            reject("invalid_path_prices"); continue
        log_levels = np.log(levels)
        minute_returns = np.diff(log_levels)
        remaining_rv = float(np.sum(minute_returns ** 2))
        har = float(r.har_rvon)
        if not np.isfinite(remaining_rv) or remaining_rv <= 0:
            reject("nonpositive_remaining_rv"); continue
        if not np.isfinite(har) or har <= 0:
            reject("invalid_har_rvon_for_jump_label"); continue
        side = int(r.side)
        signed_cumulative = np.r_[0.0, side * np.cumsum(minute_returns)]
        terminal = float(signed_cumulative[-1])
        sqrt_rv = float(np.sqrt(remaining_rv))
        z = terminal / sqrt_rv
        raw_u = np.linspace(0.0, 1.0, len(levels))
        standardized = np.interp(U61, raw_u, signed_cumulative) / sqrt_rv
        bridge = standardized - z * U61
        rolling5 = log_levels[5:] - log_levels[:-5]
        max_abs_5m = float(np.max(np.abs(rolling5)))
        jump_threshold = float(3.0 * har * np.sqrt(5.0 / 390.0))
        jump = int(max_abs_5m > jump_threshold)
        # MC1's existing implementation uses ke-k rather than the inclusive MC2 return count.
        mc1_scale = float(r.sigma14) * np.sqrt(max(end_idx - k, 1) / 390.0)
        if not np.isfinite(mc1_scale) or mc1_scale <= 0:
            reject("invalid_mc1_scale"); continue
        record = {
            "day": day,
            "year": day.year,
            "side": side,
            "remaining_fraction": len(minute_returns) / 390.0,
            "log_har_rvon": np.log(har),
            "rvm_ratio": float(r.rvm_ratio),
            "b30_n": float(r.b30_n),
            "s3_entry": float(r.s3_entry),
            "k_side": float(r.k_side),
            "gap_n": float(r.gap_n),
            "dur_rate": float(r.dur_rate),
            "sigma14": float(r.sigma14),
            "r30_n": float(r.r30_n),
            "entry_min": k,
            "spot": entry,
            "remaining_rv": remaining_rv,
            "log_remaining_rv": np.log(remaining_rv),
            "signed_terminal_return": terminal,
            "z": z,
            "jump": jump,
            "max_abs_5m_return": max_abs_5m,
            "jump_threshold": jump_threshold,
            "observed_mfe": float(np.max(signed_cumulative)),
            "observed_mae": float(np.min(signed_cumulative)),
            "mc1_scale": mc1_scale,
            "mc1_z": terminal / mc1_scale,
            "bridge": bridge,
            "entry_quote_time": pd.Timestamp(r.entry_quote_time),
        }
        rows.append(record)
    return pd.DataFrame(rows).sort_values(["day", "entry_quote_time"]).reset_index(drop=True), rejected


def build_mc1_panel(manifest: pd.DataFrame, bars) -> pd.DataFrame:
    """Reproduce the existing MC1 training panel, including early-close paths."""
    columns = list(bars.c.columns)
    rows = []
    for r in manifest.sort_values(["day", "entry_quote_time"]).itertuples(index=False):
        day = pd.Timestamp(r.day).normalize()
        hm = pd.Timestamp(r.entry_quote_time).strftime("%H:%M")
        if day not in bars.days or hm not in columns:
            continue
        k = columns.index(hm)
        last = int(bars.last_idx.loc[day])
        end = "15:50" if last >= columns.index("15:50") else columns[last]
        ke = columns.index(end)
        scale = float(r.sigma14) * np.sqrt(max(ke - k, 1) / 390.0)
        entry = float(r.entry_price)
        terminal_price = float(bars.c.loc[day, end])
        if not (np.isfinite(scale) and scale > 0 and np.isfinite(entry) and entry > 0 and
                np.isfinite(terminal_price) and terminal_price > 0):
            continue
        rows.append({
            "day": day,
            "side": int(r.side),
            "sigma14": float(r.sigma14),
            "s3_entry": float(r.s3_entry),
            "b30_n": float(r.b30_n),
            "r30_n": float(r.r30_n),
            "dur_rate": float(r.dur_rate),
            "entry_min": k,
            "mc1_z": int(r.side) * np.log(terminal_price / entry) / scale,
        })
    return pd.DataFrame(rows).sort_values("day").reset_index(drop=True)


def preprocess_mc2(train: pd.DataFrame, target: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Past-only 1/99 winsorization, median imputation, and standardization."""
    x = train[FEATURES].replace([np.inf, -np.inf], np.nan).astype(float)
    lo, hi = x.quantile(.01), x.quantile(.99)
    x = x.clip(lower=lo, upper=hi, axis=1)
    med = x.median().fillna(0.0)
    x = x.fillna(med)
    t = pd.DataFrame([target[FEATURES].astype(float)]).replace([np.inf, -np.inf], np.nan)
    t = t.clip(lower=lo, upper=hi, axis=1).fillna(med)
    mean = x.mean()
    std = x.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    return ((x - mean) / std).to_numpy(float), ((t - mean) / std).to_numpy(float)


def score_mc2(train: pd.DataFrame, target: pd.Series) -> tuple[dict[str, float] | None, str]:
    if len(train) < 120:
        return None, "fewer_than_120_past_events"
    counts = train.jump.value_counts()
    n_jump, n_cont = int(counts.get(1, 0)), int(counts.get(0, 0))
    if n_jump < 20 or n_cont < 20:
        return None, "fewer_than_20_events_in_a_state"
    x, xt = preprocess_mc2(train, target)
    ylogrv = train.log_remaining_rv.to_numpy(float)
    rv_model = Ridge(alpha=10).fit(x, ylogrv)
    rv_hat = float(rv_model.predict(xt)[0])
    rv_residual = ylogrv - rv_model.predict(x)
    jump_model = LogisticRegression(C=.1, class_weight="balanced").fit(x, train.jump.to_numpy(int))
    p_jump = float(jump_model.predict_proba(xt)[0, list(jump_model.classes_).index(1)])

    terminal_parts, weight_parts, mfe_parts, mae_parts, rv_parts = [], [], [], [], []
    for state, state_weight in ((0, 1.0 - p_jump), (1, p_jump)):
        mask = train.jump.to_numpy(int) == state
        xs = x[mask]
        z_actual = train.loc[mask, "z"].to_numpy(float)
        z_model = Ridge(alpha=10).fit(xs, z_actual)
        z_draw = float(z_model.predict(xt)[0]) + z_actual - z_model.predict(xs)
        sqrt_rv = np.exp(.5 * (rv_hat + rv_residual[mask]))
        bridges = np.stack(train.loc[mask, "bridge"].to_numpy())
        signed_paths = sqrt_rv[:, None] * (z_draw[:, None] * U61[None, :] + bridges)
        terminal_parts.append(signed_paths[:, -1])
        mfe_parts.append(signed_paths.max(axis=1))
        mae_parts.append(signed_paths.min(axis=1))
        rv_parts.append(sqrt_rv ** 2)
        weight_parts.append(np.full(mask.sum(), state_weight / mask.sum()))

    terminal = np.concatenate(terminal_parts)
    weights = np.concatenate(weight_parts)
    mfe = np.concatenate(mfe_parts)
    mae = np.concatenate(mae_parts)
    rv_draw = np.concatenate(rv_parts)
    terminal_spot = float(target.spot) * np.exp(int(target.side) * terminal)
    strike = float(target.long_strike)
    crossing = terminal_spot > strike if int(target.side) > 0 else terminal_spot < strike
    observed_crossing = float(
        float(target.terminal_spot) > strike if int(target.side) > 0 else float(target.terminal_spot) < strike
    )
    intrinsic = np.maximum(terminal_spot - strike, 0.0) if int(target.side) > 0 else np.maximum(strike - terminal_spot, 0.0)
    metrics = distribution_metrics(
        terminal, weights, float(target.signed_terminal_return), crossing, observed_crossing,
        mfe, mae, float(target.observed_mfe), float(target.observed_mae),
    )
    metrics.update({
        "expected_intrinsic": float(np.sum(weights * intrinsic)),
        "predicted_jump_probability": p_jump,
        "predicted_remaining_rv_mean": float(np.sum(weights * rv_draw)),
        "n_train": len(train),
        "n_train_jump": n_jump,
        "n_train_continuous": n_cont,
    })
    return metrics, "scored"


def score_mc1(train: pd.DataFrame, target: pd.Series) -> dict[str, float] | None:
    """Existing expanding Ridge empirical-terminal baseline on the MC2 target set."""
    valid = train[MC1_FEATURES + ["mc1_z"]].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    tr = train.loc[valid]
    if len(tr) < 60 or not np.isfinite(float(target.mc1_scale)):
        return None
    x = tr[MC1_FEATURES].astype(float)
    mean = x.mean()
    std = x.std().replace(0.0, 1.0)
    xs = ((x - mean) / std).to_numpy(float)
    xt = ((target[MC1_FEATURES].astype(float) - mean) / std).to_numpy(float).reshape(1, -1)
    model = Ridge(alpha=10).fit(xs, tr.mc1_z.to_numpy(float))
    z_draw = float(model.predict(xt)[0]) + tr.mc1_z.to_numpy(float) - model.predict(xs)
    terminal = float(target.mc1_scale) * z_draw
    weights = np.full(len(terminal), 1.0 / len(terminal))
    terminal_spot = float(target.spot) * np.exp(int(target.side) * terminal)
    strike = float(target.long_strike)
    crossing = terminal_spot > strike if int(target.side) > 0 else terminal_spot < strike
    observed_crossing = float(
        float(target.terminal_spot) > strike if int(target.side) > 0 else float(target.terminal_spot) < strike
    )
    return distribution_metrics(
        terminal, weights, float(target.signed_terminal_return), crossing, observed_crossing,
    )


def constraint_system(strikes: np.ndarray, spot: float) -> tuple[LinearConstraint, np.ndarray, np.ndarray]:
    n = len(strikes)
    eye = np.eye(n)
    intrinsic = np.maximum(spot - strikes, 0.0)
    dk = np.diff(strikes)
    slopes = np.zeros((n - 1, n))
    for i, width in enumerate(dk):
        slopes[i, i] = -1.0 / width
        slopes[i, i + 1] = 1.0 / width
    convex = slopes[1:] - slopes[:-1] if n > 2 else np.empty((0, n))
    matrix = np.vstack([eye, slopes, convex])
    lower = np.r_[intrinsic, np.full(n - 1, -1.0), np.zeros(max(n - 2, 0))]
    upper = np.r_[np.full(n, spot), np.zeros(n - 1), np.full(max(n - 2, 0), np.inf)]
    return LinearConstraint(matrix, lower, upper), intrinsic, np.full(n, spot)


def surface_violation(calls: np.ndarray, strikes: np.ndarray, spot: float) -> float:
    slopes = np.diff(calls) / np.diff(strikes)
    violations = [
        float(np.max(np.maximum(np.maximum(spot - strikes, 0.0) - calls, 0.0))),
        float(np.max(np.maximum(calls - spot, 0.0))),
        float(np.max(np.maximum(-1.0 - slopes, 0.0))),
        float(np.max(np.maximum(slopes, 0.0))),
    ]
    if len(slopes) > 1:
        violations.append(float(np.max(np.maximum(slopes[:-1] - slopes[1:], 0.0))))
    return max(violations)


def crossing_from_slopes(calls: np.ndarray, strikes: np.ndarray, target_strike: float) -> float:
    slopes = np.diff(calls) / np.diff(strikes)
    exact = np.flatnonzero(np.isclose(strikes, target_strike, rtol=0.0, atol=1e-9))
    if len(exact):
        j = int(exact[0])
        if j == 0:
            slope = slopes[0]
        elif j == len(strikes) - 1:
            slope = slopes[-1]
        else:
            slope = .5 * (slopes[j - 1] + slopes[j])
    else:
        j = int(np.searchsorted(strikes, target_strike) - 1)
        slope = slopes[int(np.clip(j, 0, len(slopes) - 1))]
    return float(np.clip(-slope, 0.0, 1.0))


def directional_crossing_from_slopes(calls: np.ndarray, strikes: np.ndarray,
                                      target_strike: float, side: int) -> float:
    """Return Q probability of finishing ITM for the directional call/put target."""
    call_cross = crossing_from_slopes(calls, strikes, target_strike)
    return call_cross if int(side) > 0 else 1.0 - call_cross


def fit_surface(target: pd.Series) -> tuple[dict, list[dict]]:
    day = pd.Timestamp(target.day).normalize()
    path20 = ROOT / day.strftime("%Y-%m-%d") / "quotes_1m_r20.parquet"
    path = path20 if path20.exists() else ROOT / day.strftime("%Y-%m-%d") / "quotes_1m.parquet"
    base = {
        "surface_file_present": path.exists(), "surface_n_observations": 0,
        "surface_n_strikes": 0, "surface_optimizer_success": False,
        "surface_normalized_rmse": np.nan, "surface_max_violation": np.nan,
        "q_cross": np.nan, "surface_accepted": False, "surface_reason": "missing_quote_file",
    }
    if not path.exists():
        return base, []
    quote = pd.read_parquet(path, columns=["strike", "right", "timestamp", "bid", "ask"])
    quote["timestamp"] = pd.to_datetime(quote.timestamp)
    decision = ny_timestamp(target.entry_quote_time) - pd.Timedelta(minutes=1)
    quote = quote[(quote.timestamp <= decision) & (quote.timestamp >= decision - pd.Timedelta(minutes=2))].copy()
    quote = quote.sort_values("timestamp").groupby(["strike", "right"], as_index=False).tail(1)
    quote = quote[(quote.bid > 0) & (quote.ask >= quote.bid)].copy()
    quote["mid"] = (quote.bid + quote.ask) / 2.0
    quote["spread"] = quote.ask - quote.bid
    quote["relative_spread"] = quote.spread / quote.mid.replace(0.0, np.nan)
    quote = quote[(quote.mid > 0) & (quote.relative_spread <= .25)].copy()
    quote = quote[quote.right.isin(["CALL", "PUT"])]
    base["surface_n_observations"] = len(quote)
    base["surface_n_strikes"] = int(quote.strike.nunique())
    if len(quote) < 12 or quote.strike.nunique() < 8:
        base["surface_reason"] = "insufficient_observations_or_strikes"
        return base, []

    spot = float(target.decision_price)
    quote["synthetic_call"] = np.where(
        quote.right.eq("CALL"), quote.mid, quote.mid + spot - quote.strike,
    )
    quote["weight"] = 1.0 / (quote.spread + .02) ** 2
    strikes = np.sort(quote.strike.unique().astype(float))
    strike_index = {strike: i for i, strike in enumerate(strikes)}
    obs_index = quote.strike.map(strike_index).to_numpy(int)
    observed = quote.synthetic_call.to_numpy(float)
    weights = quote.weight.to_numpy(float)
    weights = weights / weights.mean()
    constraint, intrinsic, upper = constraint_system(strikes, spot)

    def objective(calls: np.ndarray) -> float:
        error = calls[obs_index] - observed
        return float(np.mean(weights * error ** 2))

    def gradient(calls: np.ndarray) -> np.ndarray:
        error = calls[obs_index] - observed
        grad = np.zeros(len(calls))
        np.add.at(grad, obs_index, 2.0 * weights * error / len(error))
        return grad

    result = minimize(
        objective, intrinsic.copy(), jac=gradient, method="SLSQP", constraints=[constraint],
        options={"ftol": 1e-12, "maxiter": 1000, "disp": False},
    )
    fitted = np.asarray(result.x, float)
    violation = surface_violation(fitted, strikes, spot)
    halfspread = np.maximum(quote.spread.to_numpy(float) / 2.0, .01)
    normalized_rmse = float(np.sqrt(np.mean(((fitted[obs_index] - observed) / halfspread) ** 2)))
    q_cross = directional_crossing_from_slopes(
        fitted, strikes, float(target.long_strike), int(target.side)
    )
    accepted = bool(result.success and violation <= 1e-6 and normalized_rmse <= 1.5)
    if not result.success:
        reason = "optimizer_failure"
    elif violation > 1e-6:
        reason = "constraint_violation"
    elif normalized_rmse > 1.5:
        reason = "normalized_rmse_above_1_5"
    else:
        reason = "accepted"
    base.update({
        "surface_optimizer_success": bool(result.success),
        "surface_normalized_rmse": normalized_rmse,
        "surface_max_violation": violation,
        "q_cross": q_cross,
        "surface_accepted": accepted,
        "surface_reason": reason,
    })
    knots = []
    grouped = quote.assign(_wcall=quote.synthetic_call * quote.weight).groupby("strike")
    aggregate = grouped.agg(observation_count=("right", "size"), total_weight=("weight", "sum"),
                            weighted_call_sum=("_wcall", "sum")).reset_index()
    aggregate["weighted_observed_call"] = aggregate.weighted_call_sum / aggregate.total_weight
    amap = aggregate.set_index("strike")
    for strike, fit, low, high in zip(strikes, fitted, intrinsic, upper):
        a = amap.loc[strike]
        knots.append({
            "day": day, "strike": strike, "spot": spot,
            "observation_count": int(a.observation_count), "total_weight": float(a.total_weight),
            "weighted_observed_call": float(a.weighted_observed_call),
            "projected_call": float(fit), "intrinsic_lower_bound": float(low),
            "spot_upper_bound": float(high), "surface_accepted": accepted,
        })
    return base, knots


def target_table(manifest: pd.DataFrame, replay: pd.DataFrame, paths: pd.DataFrame) -> pd.DataFrame:
    first = manifest.sort_values(["day", "entry_quote_time"]).drop_duplicates("day", keep="first")
    replay = replay[replay.strategy.eq("OTM30_NOSTOP")].copy()
    target = replay.merge(
        first[["day", "side", "entry_quote_time", "decision_price"]], on=["day", "side"],
        how="left", validate="one_to_one",
    )
    replay_wall = pd.to_datetime(target.entry.astype(str).str[:19])
    if not replay_wall.equals(pd.to_datetime(target.entry_quote_time)):
        raise RuntimeError("OTM replay entries do not match first daily manifest events")
    target = target.merge(paths, on=["day", "side", "entry_quote_time"], how="left", validate="one_to_one")
    target["unit_replay_debit"] = target.debit / target.contracts / 100.0
    target["terminal_spot"] = target.spot * np.exp(target.side * target.signed_terminal_return)
    return target.sort_values("day").reset_index(drop=True)


def evaluate(manifest: pd.DataFrame, replay: pd.DataFrame, bars) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    paths, path_rejections = build_path_panel(manifest, bars)
    mc1_paths = build_mc1_panel(manifest, bars)
    targets = target_table(manifest, replay, paths)
    event_rows, knot_rows = [], []
    for i, target in targets.iterrows():
        path_available = bool(np.isfinite(target.remaining_rv))
        row = {
            "day": target.day, "year": int(target.year_x), "side": int(target.side),
            "entry_quote_time": target.entry_quote_time, "long_strike": float(target.long_strike),
            "decision_price": float(target.decision_price), "entry_px": float(target.entry_px),
            "unit_replay_debit": float(target.unit_replay_debit), "contracts": int(target.contracts),
            "debit": float(target.debit), "pnl": float(target.pnl), "ret": float(target.ret),
            "observed_signed_return": float(target.signed_terminal_return) if path_available else np.nan,
            "observed_remaining_rv": float(target.remaining_rv) if path_available else np.nan,
            "observed_jump": int(target.jump) if path_available else np.nan,
            "observed_crossing": float(
                float(target.terminal_spot) > float(target.long_strike) if int(target.side) > 0
                else float(target.terminal_spot) < float(target.long_strike)
            ) if path_available else np.nan,
            "observed_mfe": float(target.observed_mfe) if path_available else np.nan,
            "observed_mae": float(target.observed_mae) if path_available else np.nan,
        }
        surface, knots = fit_surface(target)
        row.update(surface)
        knot_rows.extend(knots)
        if not path_available:
            row["physical_reason"] = "target_path_unavailable_to_1550"
            row["physical_scored"] = False
            event_rows.append(row)
            continue
        train = paths[paths.day < target.day]
        mc2, reason = score_mc2(train, target)
        row["physical_reason"] = reason
        row["physical_scored"] = mc2 is not None
        if mc2 is not None:
            row.update({f"mc2_{k}": v for k, v in mc2.items()})
            train_mc1 = mc1_paths[mc1_paths.day < target.day]
            mc1 = score_mc1(train_mc1, target)
            if mc1 is None:
                row["physical_scored"] = False
                row["physical_reason"] = "mc1_baseline_unavailable"
            else:
                row.update({f"mc1_{k}": v for k, v in mc1.items()})
                row["edge_p"] = mc2["expected_intrinsic"] / float(target.unit_replay_debit) - 1.0
                row["p_cross_minus_q_cross"] = mc2["p_cross"] - float(surface["q_cross"])
        event_rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"evaluated {i + 1}/{len(targets)} targets", flush=True)
    return pd.DataFrame(event_rows), pd.DataFrame(knot_rows), path_rejections


def physical_summary(frame: pd.DataFrame, segment_type: str, segment: str) -> list[dict]:
    rows = []
    if not len(frame):
        return rows
    for model in ("mc2", "mc1"):
        rows.append({
            "segment_type": segment_type, "segment": str(segment), "model": model, "n": len(frame),
            "mean_crps": frame[f"{model}_crps"].mean(),
            "coverage80": frame[f"{model}_cover80"].mean(),
            "coverage90": frame[f"{model}_cover90"].mean(),
            "crossing_brier": frame[f"{model}_cross_brier"].mean(),
            "pit_mean": frame[f"{model}_pit"].mean(),
            "mean_terminal_error": (frame[f"{model}_terminal_mean"] - frame.observed_signed_return).mean(),
            "jump_actual_rate": frame.observed_jump.mean(),
            "jump_predicted_mean": frame.mc2_predicted_jump_probability.mean(),
            "mfe_coverage80": frame.mc2_mfe_cover80.mean() if model == "mc2" else np.nan,
            "mfe_coverage90": frame.mc2_mfe_cover90.mean() if model == "mc2" else np.nan,
            "mae_coverage80": frame.mc2_mae_cover80.mean() if model == "mc2" else np.nan,
            "mae_coverage90": frame.mc2_mae_cover90.mean() if model == "mc2" else np.nan,
        })
    return rows


def diagnostic_tables(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scored = events[events.physical_scored].copy()
    rows: list[dict] = []
    rows += physical_summary(scored, "all", "all")
    for year, group in scored.groupby("year"):
        rows += physical_summary(group, "year", str(year))
    for state, group in scored.groupby("observed_jump"):
        rows += physical_summary(group, "observed_state", "jump" if state else "continuous")
    diagnostics = pd.DataFrame(rows)

    pit_rows = []
    bins = np.linspace(0.0, 1.0, 11)
    for segment_type, segment, group in [("all", "all", scored)] + [
        ("year", str(year), group) for year, group in scored.groupby("year")
    ]:
        for model in ("mc2", "mc1"):
            counts, _ = np.histogram(group[f"{model}_pit"].to_numpy(float), bins=bins)
            for j, count in enumerate(counts):
                pit_rows.append({
                    "segment_type": segment_type, "segment": segment, "model": model,
                    "pit_bin_left": bins[j], "pit_bin_right": bins[j + 1],
                    "count": int(count), "fraction": count / len(group) if len(group) else np.nan,
                })
    pit = pd.DataFrame(pit_rows)

    surface_rows = []
    for segment, group in [("all", events)] + [(str(year), g) for year, g in events.groupby("year")]:
        accepted = group[group.surface_accepted]
        surface_rows.append({
            "segment": segment, "n": len(group), "accepted_n": len(accepted),
            "fit_rate": group.surface_accepted.mean(),
            "optimizer_success_rate": group.surface_optimizer_success.mean(),
            "accepted_normalized_rmse_mean": accepted.surface_normalized_rmse.mean(),
            "accepted_normalized_rmse_max": accepted.surface_normalized_rmse.max(),
            "accepted_max_constraint_violation": accepted.surface_max_violation.max(),
            "q_cross_min": accepted.q_cross.min(), "q_cross_max": accepted.q_cross.max(),
        })
    return diagnostics, pit, pd.DataFrame(surface_rows)


def quintile_stat(group: pd.DataFrame, score: str) -> tuple[float, float, float]:
    ranked = group[score].rank(method="first")
    quintile = pd.qcut(ranked, 5, labels=False)
    low = float(group.loc[quintile == 0, "ret"].mean())
    high = float(group.loc[quintile == 4, "ret"].mean())
    return high - low, high, low


def ranking_row(group: pd.DataFrame, segment: str, score: str, seed: int = 0) -> dict:
    group = group[[score, "ret", "pnl"]].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    n = len(group)
    if n < 10:
        return {"segment": segment, "score": score, "n": n}
    rho = float(spearmanr(group[score], group.ret).statistic)
    spread, high, low = quintile_stat(group, score)
    indices = fixed_block_indices(n, 10, 2000, seed)
    boot = np.array([quintile_stat(group.iloc[index].reset_index(drop=True), score)[0] for index in indices])
    top_n = max(1, int(np.ceil(.05 * n)))
    total_profit = float(group.pnl.sum())
    concentration = float(group.pnl.nlargest(top_n).sum() / total_profit) if total_profit > 0 else np.nan
    return {
        "segment": segment, "score": score, "n": n, "spearman": rho,
        "top_bottom_quintile_return": spread, "top_quintile_return": high,
        "bottom_quintile_return": low, "block10_ci_low": float(np.quantile(boot, .025)),
        "block10_ci_high": float(np.quantile(boot, .975)),
        "top5pct_profit_concentration": concentration,
    }


def ranking_table(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("all", events), ("dev_le_2022", events[events.year <= 2022]),
              ("test_ge_2023", events[events.year >= 2023])]
    groups += [(str(year), group) for year, group in events.groupby("year")]
    for score, available in (
        ("edge_p", events.edge_p.notna()),
        ("p_cross_minus_q_cross", events.surface_accepted & events.p_cross_minus_q_cross.notna()),
    ):
        source = events[available]
        for segment, _ in groups:
            if segment == "all":
                group = source
            elif segment == "dev_le_2022":
                group = source[source.year <= 2022]
            elif segment == "test_ge_2023":
                group = source[source.year >= 2023]
            else:
                group = source[source.year == int(segment)]
            rows.append(ranking_row(group, segment, score))
    return pd.DataFrame(rows)


def gate_table(events: pd.DataFrame, ranking: pd.DataFrame | None) -> tuple[pd.DataFrame, dict[str, bool]]:
    accepted = events[events.surface_accepted]
    scored = events[events.physical_scored]
    fit_rate = float(events.surface_accepted.mean())
    accepted_violation = float(accepted.surface_max_violation.max()) if len(accepted) else np.nan
    gate_a = bool(fit_rate >= .80 and len(accepted) and accepted_violation <= 1e-6)
    mc2_crps, mc1_crps = scored.mc2_crps.mean(), scored.mc1_crps.mean()
    cover80, cover90 = scored.mc2_cover80.mean(), scored.mc2_cover90.mean()
    mc2_brier, mc1_brier = scored.mc2_cross_brier.mean(), scored.mc1_cross_brier.mean()
    checks_b = {
        "crps_not_above_mc1": bool(mc2_crps <= mc1_crps),
        "coverage80_in_range": bool(.73 <= cover80 <= .87),
        "coverage90_in_range": bool(.84 <= cover90 <= .96),
        "crossing_brier_not_above_mc1": bool(mc2_brier <= mc1_brier),
        "at_least_250_targets": bool(len(scored) >= 250),
    }
    gate_b = all(checks_b.values())
    rows = [
        {"gate": "A", "criterion": "surface_fit_rate", "value": fit_rate, "requirement": ">=0.80", "passed": fit_rate >= .80},
        {"gate": "A", "criterion": "max_accepted_constraint_violation", "value": accepted_violation, "requirement": "<=1e-6", "passed": bool(len(accepted) and accepted_violation <= 1e-6)},
        {"gate": "B", "criterion": "mc2_mean_crps", "value": mc2_crps, "comparison": mc1_crps, "requirement": "<=MC1", "passed": checks_b["crps_not_above_mc1"]},
        {"gate": "B", "criterion": "mc2_coverage80", "value": cover80, "requirement": "[0.73,0.87]", "passed": checks_b["coverage80_in_range"]},
        {"gate": "B", "criterion": "mc2_coverage90", "value": cover90, "requirement": "[0.84,0.96]", "passed": checks_b["coverage90_in_range"]},
        {"gate": "B", "criterion": "mc2_crossing_brier", "value": mc2_brier, "comparison": mc1_brier, "requirement": "<=MC1", "passed": checks_b["crossing_brier_not_above_mc1"]},
        {"gate": "B", "criterion": "scoreable_theta_events", "value": len(scored), "requirement": ">=250", "passed": checks_b["at_least_250_targets"]},
    ]
    gate_c = False
    if gate_a and gate_b and ranking is not None and len(ranking):
        edge = ranking[ranking.score.eq("edge_p")].set_index("segment")
        dev_rho = float(edge.loc["dev_le_2022", "spearman"])
        test_rho = float(edge.loc["test_ge_2023", "spearman"])
        all_low = float(edge.loc["all", "block10_ci_low"])
        gate_c = bool(dev_rho > 0 and test_rho > 0 and all_low > 0)
        rows += [
            {"gate": "C", "criterion": "dev_edge_spearman", "value": dev_rho, "requirement": ">0", "passed": dev_rho > 0},
            {"gate": "C", "criterion": "test_edge_spearman", "value": test_rho, "requirement": ">0", "passed": test_rho > 0},
            {"gate": "C", "criterion": "all_top_bottom_ci_low", "value": all_low, "requirement": ">0", "passed": all_low > 0},
        ]
    else:
        rows.append({
            "gate": "C", "criterion": "prior_gates", "value": np.nan,
            "requirement": "A and B pass", "passed": False,
        })
    return pd.DataFrame(rows), {"A": gate_a, "B": gate_b, "C": gate_c}


def md_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    def value(x):
        if pd.isna(x): return "NA"
        if isinstance(x, (bool, np.bool_)): return "PASS" if x else "FAIL"
        if isinstance(x, (float, np.floating)): return f"{x:.{digits}f}"
        return str(x)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame[columns].itertuples(index=False, name=None):
        lines.append("| " + " | ".join(value(x) for x in row) + " |")
    return "\n".join(lines)


def write_report(
    events: pd.DataFrame, gates: pd.DataFrame, status: dict[str, bool], diagnostics: pd.DataFrame,
    surface_year: pd.DataFrame, ranking: pd.DataFrame | None, path_rejections: dict[str, int],
) -> None:
    scored = events[events.physical_scored]
    all_diag = diagnostics[(diagnostics.segment_type == "all")]
    state_diag = diagnostics[diagnostics.segment_type == "observed_state"]
    reasons = events.surface_reason.value_counts().rename_axis("reason").reset_index(name="n")
    physical_reasons = events.physical_reason.value_counts().rename_axis("reason").reset_index(name="n")
    gate_label = lambda key: "通过" if status[key] else "失败"
    root = []
    if not status["A"]:
        root.append(f"- Gate A失败。{len(events) - int(events.surface_accepted.sum())}个事件未被接受；失败原因见下表。")
    if not status["B"]:
        bfail = gates[(gates.gate == "B") & ~gates.passed].criterion.tolist()
        root.append("- Gate B失败项：`" + "`, `".join(bfail) + "`。")
        if len(state_diag):
            crps_pivot = state_diag.pivot(index="segment", columns="model", values="mean_crps")
            brier_pivot = state_diag.pivot(index="segment", columns="model", values="crossing_brier")
            for state in crps_pivot.index:
                root.append(
                    f"- {state}目标的MC2−MC1 CRPS/Brier差为"
                    f"`{crps_pivot.loc[state, 'mc2'] - crps_pivot.loc[state, 'mc1']:+.8f}`/"
                    f"`{brier_pivot.loc[state, 'mc2'] - brier_pivot.loc[state, 'mc1']:+.6f}`。"
                )
        actual_jump = float(scored.observed_jump.mean())
        predicted_jump = float(scored.mc2_predicted_jump_probability.mean())
        rv_actual = float(scored.observed_remaining_rv.mean())
        rv_predicted = float(scored.mc2_predicted_remaining_rv_mean.mean())
        root.append(
            f"- 平均jump预测概率为`{predicted_jump:.2%}`，实际标签率为`{actual_jump:.2%}`；"
            f"平均预测remaining RV为实际均值的`{rv_predicted / rv_actual:.3f}x`。"
        )
        root.append(
            "- 上述是与失败同时出现的校准偏差，不是组件级因果分解；"
            "realized-state切分不能单独识别jump权重、RV尺度、z残差或bridge各自贡献。"
        )
        annual = diagnostics[diagnostics.segment_type.eq("year")].pivot(
            index="segment", columns="model", values="mean_crps"
        )
        better = [str(year) for year in annual.index if annual.loc[year, "mc2"] <= annual.loc[year, "mc1"]]
        worse = [str(year) for year in annual.index if annual.loc[year, "mc2"] > annual.loc[year, "mc1"]]
        root.append(f"- MC2 CRPS改善年份为`{better}`，恶化年份为`{worse}`，时间稳定性不足。")
        pit_low = float((scored.mc2_pit < .1).mean()) if len(scored) else np.nan
        pit_high = float((scored.mc2_pit >= .9).mean()) if len(scored) else np.nan
        root.append(f"- MC2 PIT落在最低/最高十分位的比例为{pit_low:.1%}/{pit_high:.1%}；这是固定模型的方向/尾部诊断，不据此调参。")
    if status["A"] and status["B"] and not status["C"]:
        root.append("- Gate C失败：固定edge_P未同时满足dev/test正Spearman及全样本top-bottom区间下界大于零。")
    if all(status.values()):
        root.append("- 三个gate均通过，但既有Theta样本已被反复观察，结果仍只算探索性候选，必须等待forward shadow。")

    report = f"""# REPORT — 0DTE无套利切面 + continuous/jump path mixture（MC2）

## 冻结状态与执行范围

本报告执行预注册文件`docs/PREREG_0DTE_SURFACE_PATH_MIXTURE.md`（SHA-256 `{hashlib.sha256(PREREG.read_bytes()).hexdigest()}`）。预注册commit为`16e54d8`；本次没有修改该文件，也没有在看到结果后调整surface阈值、jump阈值、特征、alpha、C、delta、entry或exit。

固定目标是现有Theta replay中的**326个OTM30 NOSTOP合约**，每个合约与当天首个phase-0 v5事件逐一核对。physical训练池包含目标日之前且路径可构造的全部phase-0事件。路径技术排除计数：`{path_rejections}`。

## 技术歧义的事前确定性解释

- MC2路径从manifest的`entry_price`开始，并纳入`entry_quote_time`分钟close至15:50的每个分钟return；`remaining_fraction`是该分钟return数除以390。
- 5分钟jump使用entry后重叠rolling 5-minute log return的最大绝对值。
- 61点bridge按经过时间线性插值；empirical mixture不随机抽有限次数，而是逐一枚举每个状态的全部历史联合残差，状态内等权、状态间使用Logistic概率。
- surface投影使用全部合格call和parity转换后的put观测。投影WLS按`1/(spread+0.02)^2`加权；验收RMSE则对原始观测的`误差/max(NBBO半价差,$0.01)`取不加权RMSE。
- 目标strike恰为knot时，Q crossing使用左右投影斜率的平均；边界使用单边斜率。
- Gate B的target集合由physical的120/20/20要求决定，不要求surface先验收；MC1在完全相同的target集合上比较，并保留既有MC1对半日市使用实际session close的训练池定义。
- 10日block bootstrap沿按日期排序的事件行使用固定长度10、2,000次、seed 0，与仓库现有`fixed_block_indices`惯例一致。quintile先以稳定rank打破并列。正排序定义为Spearman大于零。

## Gate结果

- **Gate A：{gate_label('A')}**
- **Gate B：{gate_label('B')}**
- **Gate C：{gate_label('C') if status['A'] and status['B'] else '未评估（A/B未全部通过）'}**

{md_table(gates, ['gate', 'criterion', 'value', 'comparison', 'requirement', 'passed'])}

## Gate A：单期限切面

{md_table(surface_year, ['segment', 'n', 'accepted_n', 'fit_rate', 'accepted_normalized_rmse_mean', 'accepted_normalized_rmse_max', 'accepted_max_constraint_violation', 'q_cross_min', 'q_cross_max'])}

失败/验收原因：

{md_table(reasons, ['reason', 'n'], digits=0)}

## Gate B：physical分布

可评分原因计数：

{md_table(physical_reasons, ['reason', 'n'], digits=0)}

全样本与实际continuous/jump状态分解：

{md_table(pd.concat([all_diag, state_diag]), ['segment_type', 'segment', 'model', 'n', 'mean_crps', 'coverage80', 'coverage90', 'crossing_brier', 'pit_mean', 'jump_actual_rate', 'jump_predicted_mean', 'mfe_coverage80', 'mae_coverage80'])}

逐年误差、PIT直方图和完整path coverage保存在紧凑审计表中。PIT只用于定位偏差，不用于修改模型。

## Gate C：cheapness排序

"""
    if status["A"] and status["B"] and ranking is not None:
        report += md_table(ranking, [
            "segment", "score", "n", "spearman", "top_bottom_quintile_return",
            "block10_ci_low", "block10_ci_high", "top5pct_profit_concentration",
        ])
        report += "\n\n`edge_p`是主分数；`p_cross_minus_q_cross`仅为同一模型的次级诊断，没有据此选择规则。\n"
    else:
        report += "Gate A/B没有全部通过，因此按冻结顺序不建立或评估cheapness交易规则。事件审计表仍保存固定模型的`edge_p`和crossing概率，供复核模型计算，不作收益筛选。\n"
    report += "\n## 失败机制与停止判定\n\n" + "\n".join(root)
    report += f"""

停止规则生效：本样本不修改模型或阈值。任何后续改动必须登记为MC3，并使用新数据或明确嵌套验证。

## 审计文件

- `outputs/tables/{PREFIX}_events.csv`：逐事件surface、MC2、MC1和path诊断。
- `outputs/tables/{PREFIX}_surface_knots.csv`：逐strike观测聚合与投影call价格。
- `outputs/tables/{PREFIX}_gates.csv`：冻结gate逐项判定。
- `outputs/tables/{PREFIX}_diagnostics.csv`：all、逐年、实际jump/continuous分解。
- `outputs/tables/{PREFIX}_pit.csv`：all及逐年PIT十分位直方图。
- `outputs/tables/{PREFIX}_surface_by_year.csv`：surface逐年验收。
- `outputs/tables/{PREFIX}_ranking.csv`：仅A/B通过时生成的固定排序报告；否则为空表。
- `outputs/tables/{PREFIX}_metadata.csv`：输入方法与实现哈希、固定常数。
"""
    DOC.write_text(report, encoding="utf-8")


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(
        TAB / "v5_phase0_event_manifest_all.csv", parse_dates=["day", "entry_quote_time"],
    )
    replay = pd.read_csv(
        TAB / "thetadata_v5_structure_trades_lag0m.csv", parse_dates=["day"],
    )
    bars = load_bars("QQQ")
    events, knots, path_rejections = evaluate(manifest, replay, bars)
    diagnostics, pit, surface_year = diagnostic_tables(events)

    # Respect the preregistered validation order: only calculate ranking after A/B pass.
    preliminary, preliminary_status = gate_table(events, None)
    ranking = ranking_table(events[events.physical_scored].copy()) if preliminary_status["A"] and preliminary_status["B"] else pd.DataFrame(columns=[
        "segment", "score", "n", "spearman", "top_bottom_quintile_return",
        "top_quintile_return", "bottom_quintile_return", "block10_ci_low",
        "block10_ci_high", "top5pct_profit_concentration",
    ])
    gates, status = gate_table(events, ranking if len(ranking) else None)

    events.to_csv(TAB / f"{PREFIX}_events.csv", index=False)
    knots.to_csv(TAB / f"{PREFIX}_surface_knots.csv", index=False)
    gates.to_csv(TAB / f"{PREFIX}_gates.csv", index=False)
    diagnostics.to_csv(TAB / f"{PREFIX}_diagnostics.csv", index=False)
    pit.to_csv(TAB / f"{PREFIX}_pit.csv", index=False)
    surface_year.to_csv(TAB / f"{PREFIX}_surface_by_year.csv", index=False)
    ranking.to_csv(TAB / f"{PREFIX}_ranking.csv", index=False)
    metadata = pd.DataFrame([
        {"key": "prereg_sha256", "value": hashlib.sha256(PREREG.read_bytes()).hexdigest()},
        {"key": "implementation_sha256", "value": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        {"key": "surface_rmse_limit", "value": "1.5"},
        {"key": "surface_violation_limit", "value": "1e-6"},
        {"key": "ridge_alpha", "value": "10"},
        {"key": "logistic_c", "value": "0.1"},
        {"key": "jump_multiplier", "value": "3"},
        {"key": "minimum_train", "value": "120"},
        {"key": "minimum_each_state", "value": "20"},
        {"key": "bridge_points", "value": "61"},
        {"key": "bootstrap_repetitions", "value": "2000"},
        {"key": "bootstrap_block", "value": "10"},
        {"key": "bootstrap_seed", "value": "0"},
    ])
    metadata.to_csv(TAB / f"{PREFIX}_metadata.csv", index=False)
    write_report(events, gates, status, diagnostics, surface_year, ranking if len(ranking) else None, path_rejections)

    print("\nGate status:", status)
    print(gates.to_string(index=False))
    print("\nSurface reasons:")
    print(events.surface_reason.value_counts().to_string())
    print("\nPhysical reasons:")
    print(events.physical_reason.value_counts().to_string())
    print(f"\nWrote {len(events)} event rows and {len(knots)} surface knots.")


if __name__ == "__main__":
    main()
