"""Causal spectral volume features for intraday breakout research.

Adaptation of Wu, Zhang & Dai (2025/2026), "Spectral Volume Models".  The paper's
full three-step estimator is not reproduced verbatim; this module implements the
pre-registered, transparent version in docs/PROPOSAL_spectral_volume_noise.md:
rolling seasonal volume, Fourier-regularized expected profiles, and partial-day
variance explained at frequencies selected using prior days only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_season(x: np.ndarray, window: int = 20, min_periods: int = 10) -> np.ndarray:
    """Prior-day-only column means. x is day x intraday-bin."""
    x = np.asarray(x, float); out = np.full_like(x, np.nan)
    for i in range(len(x)):
        z = x[max(0, i - window):i]
        if len(z) < min_periods:
            continue
        ok = np.isfinite(z); n = ok.sum(0)
        out[i] = np.where(n >= min_periods, np.nansum(z, axis=0) / np.maximum(n, 1), np.nan)
    return out


def _selected_freq(profile: np.ndarray, low_k: int = 3, n_peaks: int = 3,
                   min_period: float = 3.0, max_period: float = 90.0) -> tuple[np.ndarray, np.ndarray]:
    """Indices retained by low-frequency trend + strongest eligible high frequencies."""
    n = len(profile); coef = np.fft.rfft(profile)
    k = np.arange(len(coef)); period = np.divide(n, k, out=np.full(len(k), np.inf), where=k > 0)
    eligible = (k > low_k) & (period >= min_period) & (period <= max_period)
    cand = k[eligible]
    peaks = cand[np.argsort(np.abs(coef[cand]) ** 2)[-n_peaks:]] if len(cand) else np.array([], int)
    keep = np.unique(np.r_[np.arange(min(low_k + 1, len(coef))), peaks]).astype(int)
    return keep, period[peaks]


def spectral_expected(volume: np.ndarray, window: int = 20, min_periods: int = 10,
                      low_k: int = 3, n_peaks: int = 3,
                      min_period: float = 3.0, max_period: float = 90.0) -> tuple[np.ndarray, list[list[float]]]:
    """Fourier-regularized minute-volume forecast, fitted separately with prior days.

    The forecast preserves the rolling mean's predicted daily total. Negative inverse-FFT
    values are clipped to zero and rescaled. Returns (day x bin expected volume, periods).
    """
    base = rolling_season(volume, window, min_periods); out = np.full_like(base, np.nan); periods: list[list[float]] = []
    for i, p in enumerate(base):
        if not np.isfinite(p).all() or p.sum() <= 0:
            periods.append([]); continue
        keep, pp = _selected_freq(p, low_k, n_peaks, min_period, max_period)
        c = np.fft.rfft(p); filt = np.zeros_like(c); filt[keep] = c[keep]
        y = np.fft.irfft(filt, n=len(p)); y = np.clip(y, 0, None)
        if y.sum() > 0:
            y *= p.sum() / y.sum()
        out[i] = y; periods.append(sorted(float(x) for x in pp))
    return out, periods


def pooled_training_frequencies(volume: np.ndarray, day: int, train_window: int = 60,
                                season_window: int = 20, n_peaks: int = 3,
                                min_period: float = 3.0, max_period: float = 90.0) -> np.ndarray:
    """Dominant absolute-clock Fourier frequencies from prior residual days only."""
    season = rolling_season(volume, season_window, 10)
    lo = max(0, day - train_window); powers = []
    for i in range(lo, day):
        if not (np.isfinite(volume[i]).all() and np.isfinite(season[i]).all()):
            continue
        eps = max(np.nanmedian(season[i]) * 0.01, 1.0)
        r = np.log((volume[i] + eps) / (season[i] + eps)); r -= np.polyval(np.polyfit(np.arange(len(r)), r, 1), np.arange(len(r)))
        powers.append(np.abs(np.fft.rfft(r)) ** 2)
    if len(powers) < 10:
        return np.array([], int)
    power = np.mean(powers, axis=0); n = volume.shape[1]; k = np.arange(len(power))
    period = np.divide(n, k, out=np.full(len(k), np.inf), where=k > 0)
    cand = k[(period >= min_period) & (period <= max_period) & (k > 3)]
    return cand[np.argsort(power[cand])[-n_peaks:]] if len(cand) else np.array([], int)


def partial_periodic_share(volume: np.ndarray, decision_bins: list[int], train_window: int = 60,
                           season_window: int = 20, n_peaks: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Causal partial-day spectral explained share and dominant period.

    At day i, frequencies are selected from days <i. At decision k, only bins <=k are
    regressed on fixed absolute-clock sine/cosine bases after removing intercept/trend.
    """
    nday, nbin = volume.shape; season = rolling_season(volume, season_window, 10)
    score = np.full((nday, len(decision_bins)), np.nan); dom = np.full_like(score, np.nan)
    for i in range(nday):
        freq = pooled_training_frequencies(volume, i, train_window, season_window, n_peaks)
        if not len(freq) or not np.isfinite(season[i]).all():
            continue
        eps = max(np.nanmedian(season[i]) * 0.01, 1.0)
        rfull = np.log((volume[i] + eps) / (season[i] + eps))
        for j, end in enumerate(decision_bins):
            if end < 29: continue
            t = np.arange(end + 1); y = rfull[:end + 1]
            ok = np.isfinite(y)
            if ok.sum() < 25: continue
            t, y = t[ok], y[ok]
            trend = np.column_stack([np.ones(len(t)), t])
            bt, *_ = np.linalg.lstsq(trend, y, rcond=None); yd = y - trend @ bt
            Xparts = []
            for f in freq:
                Xparts.extend([np.sin(2*np.pi*f*t/nbin), np.cos(2*np.pi*f*t/nbin)])
            X = np.column_stack(Xparts); b, *_ = np.linalg.lstsq(X, yd, rcond=None); fit = X @ b
            den = np.sum(yd ** 2)
            score[i, j] = np.clip(np.sum(fit ** 2) / den, 0, 1) if den > 0 else 0.0
            amp = b.reshape(-1, 2); best = freq[np.argmax(np.sum(amp ** 2, axis=1))]
            dom[i, j] = nbin / best
    return score, dom


def periodogram_summary(x: np.ndarray, seconds_per_bin: float = 1.0,
                        min_period: float = 2.0, max_period: float = 300.0) -> dict:
    """Dominant period and power share for one equally spaced, de-trended series."""
    x = np.asarray(x, float); ok = np.isfinite(x)
    if ok.sum() < 20:
        return {"period": np.nan, "share": np.nan, "n": int(ok.sum())}
    x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]); t = np.arange(len(x))
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    p = np.abs(np.fft.rfft(x)) ** 2; k = np.arange(len(p))
    period = np.divide(len(x) * seconds_per_bin, k, out=np.full(len(k), np.inf), where=k > 0)
    elig = (period >= min_period) & (period <= max_period) & (k > 0)
    if not elig.any() or p[elig].sum() <= 0:
        return {"period": np.nan, "share": np.nan, "n": len(x)}
    kk = k[elig][np.argmax(p[elig])]
    return {"period": float(period[kk]), "share": float(p[kk] / p[elig].sum()), "n": len(x)}
