"""Paper-parameter reconstruction for the v5 signed-flow continuation question.

Implements the frozen plan in docs/PROPOSAL_PAPER_SPECTRAL_CONTINUITY_REDO.md.
The Wu--Zhang--Dai volume estimator is applied to prior full sessions only:
3-second trade counts, q=100, n=500, lambda_j=j*pi/n, and lags 0..500.

Signed-flow phase is explicitly an adaptation. The paper's a_j^2 estimator is
unsigned and does not identify a current directional phase.
"""
from __future__ import annotations

import glob
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

HFROOT = Path(os.environ.get("HF_DATA", "/projects/sandbox/data_hf"))
ROOT = HFROOT / "mdrec"
TAB = REPO / "outputs" / "tables"

BIN_SECONDS = 3
SESSION_SECONDS = 6 * 60 * 60 + 30 * 60
BINS = SESSION_SECONDS // BIN_SECONDS
Q = 100
N_FREQ = 500
MIN_PRIOR_SESSIONS = 5
MIN_ACTIVE_SECOND_SHARE = 0.95
TOP_K = 3


def rth_seconds(ts: pd.Series, day: str) -> pd.Series:
    """Seconds from 09:30:00, retaining regular-session observations only."""
    midnight = pd.Timestamp(day)
    out = (ts - midnight).dt.total_seconds() - (9 * 60 * 60 + 30 * 60)
    return out.astype("int64")


def parse_tick_timestamps(values: pd.Series) -> pd.Series:
    """Parse recorder files that mix fractional-second and second-only timestamps."""
    return pd.to_datetime(values, format="mixed", errors="coerce")


def full_session_reason(seconds: pd.Series) -> str:
    """Apply the frozen RTH start/end/coverage integrity gate."""
    if seconds.empty:
        return "no_rth_ticks"
    active_share = seconds.nunique() / SESSION_SECONDS
    if seconds.min() > 5 * 60:
        return f"rth_starts_late={seconds.min()}s"
    if seconds.max() < SESSION_SECONDS - 5 * 60:
        return f"rth_ends_early={seconds.max()}s"
    if active_share < MIN_ACTIVE_SECOND_SHARE:
        return f"active_second_share={active_share:.3f}"
    return "ok"


def load_session(day: str):
    """Return paper inputs (3-sec trade counts, signed volume, last trade price) or a reason."""
    fields = ["time", "price", "volume", "direction", "sequence"]
    pieces = []
    unreadable = []
    for path in glob.glob(str(ROOT / day / "US.QQQ_ticker_*.csv.gz")):
        try:
            pieces.append(pd.read_csv(path, compression="gzip", usecols=fields, on_bad_lines="skip"))
        except (EOFError, OSError, ValueError, zlib.error) as error:
            unreadable.append(f"{Path(path).name}:{type(error).__name__}")
    if unreadable:
        # A partial session can look complete by active-second coverage, but its
        # trade-count spectrum is no longer the recorded session. Do not repair it.
        return None, f"unreadable_ticker_chunk={len(unreadable)}"
    if not pieces:
        return None, "no_ticker_files"
    ticks = pd.concat(pieces, ignore_index=True).drop_duplicates("sequence")
    ticks["ts"] = parse_tick_timestamps(ticks.time)
    ticks["price"] = pd.to_numeric(ticks.price, errors="coerce")
    ticks["volume"] = pd.to_numeric(ticks.volume, errors="coerce")
    ticks = ticks.dropna(subset=["ts", "price", "volume"])
    if ticks.empty:
        return None, "no_valid_ticks"
    seconds = rth_seconds(ticks.ts, day)
    in_rth = (seconds >= 0) & (seconds < SESSION_SECONDS)
    ticks = ticks.loc[in_rth].copy()
    seconds = seconds.loc[in_rth]
    if ticks.empty:
        return None, "no_rth_ticks"
    reason = full_session_reason(seconds)
    if reason != "ok":
        return None, reason
    active_share = seconds.nunique() / SESSION_SECONDS
    ticks["bin"] = (seconds // BIN_SECONDS).to_numpy()
    ticks["signed"] = np.where(ticks.direction.eq("BUY"), ticks.volume,
                               np.where(ticks.direction.eq("SELL"), -ticks.volume, 0.0))
    grouped = ticks.groupby("bin").agg(
        trades=("sequence", "size"), signed=("signed", "sum"), price=("price", "last"),
    ).reindex(range(BINS))
    grouped[["trades", "signed"]] = grouped[["trades", "signed"]].fillna(0.0)
    grouped["price"] = grouped.price.ffill().bfill()
    if grouped.price.isna().any():
        return None, "unpriceable_rth"
    return {
        "trades": grouped.trades.to_numpy(float),
        "signed": grouped.signed.to_numpy(float),
        "price": grouped.price.to_numpy(float),
        "active_second_share": active_share,
        "ticks": len(ticks),
    }, "ok"


def paper_spectrum(prior_trade_counts: np.ndarray):
    """Wu--Zhang--Dai three-step estimator on prior cross-day mean trade counts.

    Returns raw a^2 estimates. Negative finite-sample values are preserved here;
    energy summaries decide explicitly how to handle them.
    """
    values = np.asarray(prior_trade_counts, float)
    if values.ndim != 2 or values.shape[1] != BINS:
        raise ValueError(f"expected D x {BINS} prior count matrix")
    profile = values.mean(axis=0)
    kernel = np.full(2 * Q + 1, 1.0 / (2 * Q + 1))
    trend = np.convolve(profile, kernel, mode="valid")
    detrended = profile[Q:BINS - Q] - trend
    detrended -= detrended.mean()
    usable = len(detrended)
    gamma = np.empty(N_FREQ + 1)
    for lag in range(N_FREQ + 1):
        gamma[lag] = np.dot(detrended[:usable - lag], detrended[lag:]) / (usable - lag)
    lag = np.arange(1, N_FREQ + 1, dtype=float)
    frequency_index = np.arange(1, N_FREQ + 1, dtype=float)
    cosines = np.cos(np.pi / N_FREQ * np.outer(lag, frequency_index))
    a2 = 2.0 / N_FREQ * (2.0 * gamma[1:] @ cosines + gamma[0])
    fvr = a2 / (2.0 * gamma[0]) if gamma[0] > 0 else np.full(N_FREQ, np.nan)
    period_seconds = 2.0 * N_FREQ * BIN_SECONDS / frequency_index
    return {
        "profile": profile,
        "trend": trend,
        "detrended": detrended,
        "gamma": gamma,
        "a2": a2,
        "fvr": fvr,
        "j": frequency_index.astype(int),
        "period_seconds": period_seconds,
    }


def energy_summary(spectrum):
    """Paper fVR diagnostics, with top-three selection frozen for phase adaptation."""
    positive = np.where(np.isfinite(spectrum["a2"]) & (spectrum["a2"] > 0))[0]
    ordered = positive[np.argsort(spectrum["a2"][positive])[::-1]]
    selected = ordered[:TOP_K]
    if len(selected) < TOP_K:
        return None
    raw = spectrum["fvr"]
    return {
        "selected_index": selected,
        "peak_fvr": float(raw[selected[0]]),
        "top3_fvr": float(raw[selected].sum()),
        "dominant_j": int(spectrum["j"][selected[0]]),
        "dominant_period_seconds": float(spectrum["period_seconds"][selected[0]]),
        "selected_j": ";".join(str(int(spectrum["j"][i])) for i in selected),
        "selected_periods_seconds": ";".join(f"{spectrum['period_seconds'][i]:.3f}" for i in selected),
        "selected_fvr": ";".join(f"{raw[i]:.10f}" for i in selected),
        "raw_negative_a2_share": float((spectrum["a2"] < 0).mean()),
    }


def signed_imbalance(signed: np.ndarray, entry_bin: int, side: int):
    """Five-minute aligned signed-flow imbalance from the same losslessly parsed bins."""
    lookback = 5 * 60 // BIN_SECONDS
    if entry_bin < lookback:
        return None
    window = np.asarray(signed[entry_bin - lookback:entry_bin], float)
    denominator = np.abs(window).sum()
    return None if denominator <= 0 else float(side * window.sum() / denominator)


def signed_phase_features(signed: np.ndarray, entry_bin: int, side: int, selected_j: np.ndarray):
    """Minimal signed-flow extension on paper-selected frequencies.

    The OLS uses every completed 3-second bin from the open through the bin before
    execution. It has an intercept plus cosine/sine terms only, so no additional
    lookback or trend parameter is introduced.
    """
    if entry_bin < 3 * TOP_K + 2 or entry_bin + 20 >= len(signed):
        return None
    time = np.arange(entry_bin, dtype=float)
    lambdas = np.pi * (selected_j.astype(float) + 1.0) / N_FREQ
    columns = [np.ones(entry_bin)]
    for lam in lambdas:
        columns.extend((np.cos(lam * time), np.sin(lam * time)))
    design = np.column_stack(columns)
    beta = np.linalg.lstsq(design, signed[:entry_bin], rcond=None)[0]
    future = np.arange(entry_bin, entry_bin + 20, dtype=float)
    forecast = np.zeros(len(future))
    for number, lam in enumerate(lambdas):
        forecast += beta[1 + 2 * number] * np.cos(lam * future)
        forecast += beta[2 + 2 * number] * np.sin(lam * future)
    scale = float(np.std(signed[:entry_bin], ddof=1))
    if not np.isfinite(scale) or scale <= 0:
        return None
    actual = signed[entry_bin:entry_bin + 20]
    return {
        "phase_3s": float(side * forecast[0] / scale),
        "phase_60s": float(side * forecast.mean() / scale),
        "actual_flow_60s": float(side * actual.mean() / scale),
        "actual_flow_3s": float(side * actual[0] / scale),
        "pre_flow_sd": scale,
        "phase_design_rank": int(np.linalg.matrix_rank(design)),
    }


def price_returns(price: np.ndarray, entry_bin: int, side: int):
    """Strictly forward labels from the last completed 3-second bin before execution.

    The v5 fill is at the next minute's open. With only 3-second tick aggregates, the
    conservative entry reference is the last trade in [entry-3s, entry), not the
    last trade in the bin beginning at the entry timestamp. Each endpoint likewise
    precedes its named horizon: [entry+57s, entry+60s), etc.
    """
    if entry_bin < 1 or entry_bin + 600 > len(price) or price[entry_bin - 1] <= 0:
        return None
    p0 = price[entry_bin - 1]
    return {
        "r1m": float(side * np.log(price[entry_bin + 19] / p0)),
        "r5m": float(side * np.log(price[entry_bin + 99] / p0)),
        "r30m": float(side * np.log(price[entry_bin + 599] / p0)),
    }


def session_dates():
    return sorted(path.name for path in ROOT.iterdir() if path.is_dir() and path.name.startswith("20"))


def clustered_table(frame: pd.DataFrame):
    predictors = ["peak_fvr", "top3_fvr", "imb5", "phase_3s", "phase_60s"]
    rows = []
    targets = ["actual_flow_60s", "r1m", "r5m", "r30m"]
    for target in targets:
        for name in predictors:
            data = frame[["day", target, name]].replace([np.inf, -np.inf], np.nan).dropna()
            if data.day.nunique() < 5:
                continue
            fit = sm.OLS(data[target], sm.add_constant(data[[name]])).fit(
                cov_type="cluster", cov_kwds={"groups": data.day})
            rows.append(dict(model="univariate", target=target, term=name,
                             beta=fit.params[name], t=fit.tvalues[name], p=fit.pvalues[name],
                             n=len(data), days=data.day.nunique()))
        data = frame[["day", target, *predictors]].replace([np.inf, -np.inf], np.nan).dropna()
        if data.day.nunique() >= 5:
            fit = sm.OLS(data[target], sm.add_constant(data[predictors])).fit(
                cov_type="cluster", cov_kwds={"groups": data.day})
            for name in predictors:
                rows.append(dict(model="joint", target=target, term=name,
                                 beta=fit.params[name], t=fit.tvalues[name], p=fit.pvalues[name],
                                 n=len(data), days=data.day.nunique()))
    return pd.DataFrame(rows)


def daily_high_low(frame: pd.DataFrame):
    """Equal-weight within-day median splits for variables that vary across phases.

    Paper fVR is deliberately constant within a session, so a within-day split for
    it is undefined. It remains in the cross-day clustered regressions above.
    """
    rows = []
    for predictor in ("imb5", "phase_3s", "phase_60s"):
        for target in ("actual_flow_60s", "r1m", "r5m", "r30m"):
            for day, group in frame.groupby("day", sort=True):
                data = group[[predictor, target]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(data) < 2 or data[predictor].nunique() < 2:
                    continue
                median = data[predictor].median()
                high = data.loc[data[predictor] >= median, target]
                low = data.loc[data[predictor] < median, target]
                if high.empty or low.empty:
                    continue
                rows.append(dict(day=day, predictor=predictor, target=target, n=len(data),
                                 high_minus_low=high.mean() - low.mean()))
    return pd.DataFrame(rows)


def daily_high_low_summary(daily: pd.DataFrame):
    if daily.empty:
        return pd.DataFrame(columns=["predictor", "target", "days", "mean_high_minus_low", "positive_days"])
    return daily.groupby(["predictor", "target"], as_index=False).agg(
        days=("day", "nunique"),
        mean_high_minus_low=("high_minus_low", "mean"),
        median_high_minus_low=("high_minus_low", "median"),
        positive_days=("high_minus_low", lambda x: int((x > 0).sum())),
    )


def main():
    entries = pd.read_csv(TAB / "spectral_flow_continuity_events.csv", parse_dates=["day"])
    entries["entry_time"] = pd.to_datetime(entries.day.dt.strftime("%Y-%m-%d") + " " + entries.clock) + pd.Timedelta(minutes=1)
    raw, status = {}, {}
    for day in session_dates():
        raw[day], status[day] = load_session(day)
        print(day, status[day], flush=True)
    valid_days = sorted(day for day, value in raw.items() if value is not None)
    sessions = pd.DataFrame([
        dict(day=day, accepted=raw[day] is not None, reason=status[day],
             active_second_share=(raw[day] or {}).get("active_second_share", np.nan),
             ticks=(raw[day] or {}).get("ticks", np.nan))
        for day in sorted(status)
    ])
    daily_spectra, rows = {}, []
    for event in entries.itertuples(index=False):
        day = event.day.strftime("%Y-%m-%d")
        entry_time = pd.Timestamp(event.entry_time)
        entry_seconds = int((entry_time - event.day.normalize()).total_seconds() - 9 * 3600 - 30 * 60)
        entry_bin = entry_seconds // BIN_SECONDS
        prior = [candidate for candidate in valid_days if candidate < day]
        base = dict(day=event.day, phase=int(event.phase), clock=event.clock, side=int(event.side),
                    entry_time=entry_time, entry_bin=entry_bin, prior_sessions=len(prior), paper_status="")
        if day not in raw or raw[day] is None:
            rows.append({**base, "paper_status": "entry_session_invalid"})
            continue
        if len(prior) < MIN_PRIOR_SESSIONS:
            rows.append({**base, "paper_status": "fewer_than_5_prior_complete_sessions"})
            continue
        if day not in daily_spectra:
            counts = np.stack([raw[item]["trades"] for item in prior])
            daily_spectra[day] = paper_spectrum(counts)
        energy = energy_summary(daily_spectra[day])
        if energy is None:
            rows.append({**base, "paper_status": "no_three_positive_paper_frequencies"})
            continue
        imbalance = signed_imbalance(raw[day]["signed"], entry_bin, int(event.side))
        if imbalance is None:
            rows.append({**base, "paper_status": "insufficient_preentry_signed_flow"})
            continue
        phase = signed_phase_features(raw[day]["signed"], entry_bin, int(event.side), energy["selected_index"])
        returns = price_returns(raw[day]["price"], entry_bin, int(event.side))
        if phase is None or returns is None:
            rows.append({**base, **energy, "paper_status": "entry_outside_phase_or_price_horizon"})
            continue
        rows.append({**base, **energy, "imb5": imbalance, **phase, **returns, "paper_status": "scored"})
    events = pd.DataFrame(rows)
    scored = events[events.paper_status.eq("scored")].copy()
    summary = clustered_table(scored)
    daily = daily_high_low(scored)
    daily_summary = daily_high_low_summary(daily)
    TAB.mkdir(parents=True, exist_ok=True)
    events.to_csv(TAB / "paper_spectral_continuity_redo_events.csv", index=False)
    sessions.to_csv(TAB / "paper_spectral_continuity_redo_sessions.csv", index=False)
    summary.to_csv(TAB / "paper_spectral_continuity_redo_summary.csv", index=False)
    daily.to_csv(TAB / "paper_spectral_continuity_redo_daily_high_low.csv", index=False)
    daily_summary.to_csv(TAB / "paper_spectral_continuity_redo_daily_high_low_summary.csv", index=False)
    print("\nstatus\n", events.paper_status.value_counts().to_string())
    print("\nscored", len(scored), "events on", scored.day.nunique(), "days")
    if len(scored):
        print(scored[["prior_sessions", "peak_fvr", "top3_fvr", "dominant_period_seconds", "phase_3s", "phase_60s", "actual_flow_60s", "r30m"]].describe().round(6).to_string())
        print("\n", summary.round(6).to_string(index=False))
        print("\nDaily equal-weight high-minus-low\n", daily_summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
