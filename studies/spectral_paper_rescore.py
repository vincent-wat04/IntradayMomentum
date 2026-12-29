"""Rescore the frozen v5-entry continuity sample with a paper-style spectral decomposition.

Wu, Zhang and Dai recover high-frequency volume periodicity and summarize it by the
share of seasonally adjusted variation at a small set of execution cadences. The
open description of that measure uses the canonical periods 10, 15, 20, 30, 60 and
300 seconds. Their numerical autocovariance truncation H is not in the sources
available here, so H is set to the longest of those periods, 300 one-second lags,
and is not searched.

This does not select a trading rule. It recomputes spectral concentration and the
phase projection on the same 447 events already saved by the continuity pilot.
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
TAB = HERE.parent / "outputs" / "tables"
ROOT = Path(os.environ.get("HF_DATA", "/projects/sandbox/data_hf")) / "mdrec"
PERIODS = (10, 15, 20, 30, 60, 300)  # published canonical execution intervals, in seconds
H_LAGS = 300                          # longest canonical period; not a searched bandwidth
SESSION = 6 * 3600 + 30 * 60


def one_second(day):
    """Clock-time one-second signed flow and volume. Empty seconds stay zero."""
    frames = []
    use = ["time", "price", "volume", "direction", "sequence"]
    for path in glob.glob(str(ROOT / day / "US.QQQ_ticker_*.csv.gz")):
        try:
            frames.append(pd.read_csv(path, compression="gzip", usecols=use, on_bad_lines="skip"))
        except (EOFError, OSError, ValueError, zlib.error):
            continue
    if not frames:
        return None
    ticks = pd.concat(frames, ignore_index=True).drop_duplicates("sequence")
    ticks["ts"] = pd.to_datetime(ticks["time"], errors="coerce")
    ticks["price"] = pd.to_numeric(ticks["price"], errors="coerce")
    ticks["volume"] = pd.to_numeric(ticks["volume"], errors="coerce")
    ticks = ticks.dropna(subset=["ts", "price", "volume"])
    clock = ticks["ts"].dt.time
    ticks = ticks[(clock >= pd.Timestamp("09:30").time()) & (clock < pd.Timestamp("16:00").time())]
    if ticks.empty:
        return None
    origin = pd.Timestamp(day)
    second = ((ticks["ts"] - origin).dt.total_seconds() - (9 * 3600 + 30 * 60)).astype(int)
    second = second.clip(0, SESSION - 1)
    signed = np.where(ticks["direction"].eq("BUY"), ticks["volume"], np.where(ticks["direction"].eq("SELL"), -ticks["volume"], 0.0))
    frame = pd.DataFrame({"second": second, "q": signed, "v": ticks["volume"].to_numpy(), "px": ticks["price"].to_numpy()})
    grouped = frame.groupby("second").agg(q=("q", "sum"), v=("v", "sum"), px=("px", "last"))
    out = grouped.reindex(range(SESSION))
    out[["q", "v"]] = out[["q", "v"]].fillna(0.0)
    out["px"] = out["px"].ffill().bfill()
    return out


def seasonal_profiles(days, cache):
    """Prior-day mean of one-second volume and signed flow. No same-day information."""
    volume = {day: cache[day].v.to_numpy() for day in days}
    flow = {day: cache[day].q.to_numpy() for day in days}
    profiles = {}
    for index, day in enumerate(days):
        prior = days[:index]
        if len(prior) < 5:
            profiles[day] = None
            continue
        use = prior[-20:]
        profiles[day] = {
            "v": np.mean([volume[item] for item in use], axis=0),
            "q": np.mean([flow[item] for item in use], axis=0),
        }
    return profiles


def bartlett_spectra(series):
    """Autocovariance spectra at the canonical periods, truncated at H_LAGS."""
    x = np.asarray(series, float)
    x = x - x.mean()
    n = len(x)
    gamma = np.correlate(x, x, mode="full")[n - 1:n + H_LAGS] / n
    lags = np.arange(1, H_LAGS + 1)
    weighted = (1.0 - lags / (H_LAGS + 1.0)) * gamma[1:]
    return {period: float(gamma[0] + 2.0 * np.sum(weighted * np.cos(2.0 * np.pi * lags / period)))
            for period in PERIODS}


def harmonic_fit(series, periods):
    """Joint and single-period R^2 of the canonical sinusoids, plus dominant-period coefficients."""
    x = np.asarray(series, float)
    t = np.arange(len(x))
    columns = [np.ones(len(t))]
    singles = []
    for period in periods:
        sine = np.sin(2.0 * np.pi * t / period)
        cosine = np.cos(2.0 * np.pi * t / period)
        columns.extend((sine, cosine))
        design = np.column_stack((np.ones(len(t)), sine, cosine))
        beta = np.linalg.lstsq(design, x, rcond=None)[0]
        fitted = design @ beta
        total = np.sum((x - x.mean()) ** 2)
        singles.append((period, 1.0 - np.sum((x - fitted) ** 2) / total if total > 0 else np.nan, beta))
    design = np.column_stack(columns)
    beta = np.linalg.lstsq(design, x, rcond=None)[0]
    fitted = design @ beta
    total = np.sum((x - x.mean()) ** 2)
    joint = 1.0 - np.sum((x - fitted) ** 2) / total if total > 0 else np.nan
    dominant = max(singles, key=lambda item: item[1] if np.isfinite(item[1]) else -np.inf)
    return joint, dominant


def project_cycle(beta, period, start, horizon):
    """Extrapolate only the sinusoidal component. The intercept is the recent level, not the phase."""
    t = np.arange(start, start + horizon)
    return beta[1] * np.sin(2.0 * np.pi * t / period) + beta[2] * np.cos(2.0 * np.pi * t / period)


def score_event(day_frame, profile, entry_second, side):
    if entry_second <= H_LAGS + 60 or entry_second + 1800 >= SESSION:
        return None
    start = max(0, entry_second - 1800)  # at most the prior 30 minutes; all of it is pre-entry
    segment = slice(start, entry_second)
    flow = day_frame.q.to_numpy()[segment]
    volume = day_frame.v.to_numpy()[segment]
    if profile is None:
        flow_residual = flow - np.linspace(flow[0], flow[-1], len(flow))
        volume_residual = volume - np.linspace(volume[0], volume[-1], len(volume))
        seasonal_days = 0
    else:
        flow_residual = flow - profile["q"][segment]
        baseline = np.maximum(profile["v"][segment], 1.0)
        volume_residual = np.log((volume + 1.0) / (baseline + 1.0))
        seasonal_days = 20
    volume_joint, volume_dominant = harmonic_fit(volume_residual, PERIODS)
    flow_joint, flow_dominant = harmonic_fit(flow_residual, PERIODS)
    period, _, beta = flow_dominant
    scale = np.std(flow_residual) + 1e-9
    n = len(flow_residual)
    cycle_now = beta[1] * np.sin(2.0 * np.pi * n / period) + beta[2] * np.cos(2.0 * np.pi * n / period)
    amplitude = np.hypot(beta[1], beta[2]) + 1e-9
    next_minute = side * np.mean(project_cycle(beta, period, n, 60)) / scale
    next_half_hour = side * np.mean(project_cycle(beta, period, n, 1800)) / scale
    phase_now = side * cycle_now / amplitude
    spectra = {f"flow_spectrum_{period}": value for period, value in bartlett_spectra(flow_residual).items()}
    return dict(paper_volume_r2=volume_joint, paper_volume_period=volume_dominant[0],
                paper_conc=flow_joint, paper_period=period, paper_fcst60=next_minute,
                paper_fcst30m=next_half_hour, paper_phase_now=phase_now, paper_single_r2=flow_dominant[1],
                seasonal_days=seasonal_days, pre_seconds=entry_second - start, **spectra)


def clustered(frame, target, columns):
    design = frame[columns].replace([np.inf, -np.inf], np.nan)
    valid = np.isfinite(design).all(axis=1) & np.isfinite(frame[target])
    if valid.sum() < 30:
        return None
    fit = sm.OLS(frame.loc[valid, target], sm.add_constant(design.loc[valid])).fit(
        cov_type="cluster", cov_kwds={"groups": frame.loc[valid, "day"]})
    rows = []
    for name in columns:
        rows.append(dict(target=target, term=name, beta_bp=fit.params[name] * 1e4,
                         t=fit.tvalues[name], p=fit.pvalues[name], n=int(valid.sum()),
                         days=int(frame.loc[valid, "day"].nunique())))
    return rows


def main():
    events = pd.read_csv(TAB / "spectral_flow_continuity_events.csv", parse_dates=["day"])
    events["entry_second"] = events.clock.str.slice(0, 2).astype(int) * 3600 + events.clock.str.slice(3, 5).astype(int) * 60 + 60 - (9 * 3600 + 30 * 60)
    days = [str(day.date()) for day in sorted(events.day.unique())]
    cache = {}
    for day in days:
        cache[day] = one_second(day)
        print("loaded", day, "none" if cache[day] is None else int((cache[day].v > 0).sum()), flush=True)
    usable = [day for day in days if cache[day] is not None]
    profiles = seasonal_profiles(usable, cache)
    rows = []
    for event in events.itertuples(index=False):
        day = str(event.day.date())
        if cache.get(day) is None:
            continue
        scored = score_event(cache[day], profiles.get(day), int(event.entry_second), int(event.side))
        if scored is None:
            continue
        rows.append(dict(day=event.day, phase=event.phase, clock=event.clock, side=event.side,
                         imb5=event.imb5, old_conc=event.spec_conc, old_period=event.dominant_period,
                         old_fcst60=event.flow_fcst60, old_continuity=event.continuity,
                         r1m=event.r1m, r5m=event.r5m, r30m=event.r30m, **scored))
    out = pd.DataFrame(rows)
    out["paper_continuity"] = out.imb5 * out.paper_conc * out.paper_fcst60
    out["paper_level_continuity"] = out.imb5 * out.paper_conc
    out["paper_phase_continuity"] = out.imb5 * out.paper_conc * out.paper_phase_now
    print("rescored", len(out), "days", out.day.nunique(), flush=True)
    print(out[["old_conc", "paper_conc", "paper_volume_r2", "old_fcst60", "paper_fcst60", "paper_fcst30m", "paper_phase_now"]].describe().round(4).to_string())
    print("dominant flow periods:\n", out.paper_period.value_counts().sort_index().to_string())
    results = []
    for target in ("r1m", "r5m", "r30m"):
        for columns in (
            ["old_continuity"],
            ["paper_continuity"],
            ["paper_level_continuity"],
            ["paper_conc", "paper_fcst60", "paper_fcst30m", "paper_phase_now"],
            ["paper_phase_continuity"],
        ):
            results.extend(clustered(out, target, columns) or [])
    summary = pd.DataFrame(results)
    print("\n", summary.round(4).to_string(index=False))
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "spectral_paper_rescore_events.csv", index=False)
    summary.to_csv(TAB / "spectral_paper_rescore_summary.csv", index=False)


if __name__ == "__main__":
    main()
