"""Causal multi-scale spectral features for actual Noise-Band breakout events.

This module intentionally does not alter historical ``spectral_volume.py``. It
separates mean-profile Fourier spectra from average-daily-power spectra and
computes all event features from minute bars strictly before the decision bar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal.windows import hann

BANDS = ((5.0, 10.0), (10.0, 30.0), (30.0, 60.0))
WINDOW_MINUTES = 120
PROFILE_DAYS = 20
EPS = 1e-12


@dataclass(frozen=True)
class SpectralSpec:
    window: int = WINDOW_MINUTES
    profile_days: int = PROFILE_DAYS
    bands: tuple[tuple[float, float], ...] = BANDS


def _as_1d(x):
    out = np.asarray(x, dtype=float)
    if out.ndim != 1:
        raise ValueError("expected a one-dimensional series")
    return out


def linear_detrend(x):
    """Remove a least-squares line after finite-value validation."""
    x = _as_1d(x)
    if not np.isfinite(x).all():
        raise ValueError("spectral input contains missing observations")
    t = np.arange(len(x), dtype=float)
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)), t]), x, rcond=None)[0]
    return x - (beta[0] + beta[1] * t)


def tapered_power(x):
    """Linearly detrend, Hann taper, and return one-sided Parseval-normalized power."""
    z = linear_detrend(x)
    taper = hann(len(z), sym=False)
    transformed = np.fft.rfft(z * taper)
    power = np.abs(transformed) ** 2 / max(np.sum(taper ** 2), EPS)
    frequency = np.fft.rfftfreq(len(z), d=1.0)
    period = np.divide(1.0, frequency, out=np.full_like(frequency, np.inf), where=frequency > 0)
    return frequency, period, power


def band_mask(period, low, high):
    """Disjoint period bands with boundary assigned to the shorter-period band."""
    if low == BANDS[0][0]:
        return (period >= low) & (period <= high)
    return (period > low) & (period <= high)


def spectrum_summary(x, bands=BANDS):
    """Band energy, entropy, and concentration from a fixed tapered spectrum."""
    _, period, power = tapered_power(x)
    non_dc = np.isfinite(period) & (period > 0)
    total = power[non_dc].sum()
    weights = power[non_dc] / max(total, EPS)
    entropy = -np.sum(weights[weights > 0] * np.log(weights[weights > 0])) / np.log(len(weights))
    out = {
        "spectral_entropy": float(entropy),
        "spectral_concentration": float(power[non_dc].max() / max(total, EPS)),
        "spectral_total_power": float(total),
    }
    for number, (low, high) in enumerate(bands, start=1):
        mask = band_mask(period, low, high)
        out[f"band{number}_energy"] = float(power[mask].sum() / max(total, EPS))
    return out


def mean_profile_spectrum(history_volume):
    """Spectrum of the cross-day mean minute-volume profile."""
    values = np.asarray(history_volume, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("mean-profile spectrum requires a finite day x minute matrix")
    return spectrum_summary(values.mean(axis=0))


def average_daily_power_spectrum(history_volume, bands=BANDS):
    """Average the daily tapered power spectra; distinct from FFT(mean profile)."""
    values = np.asarray(history_volume, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("average-daily-power requires a finite day x minute matrix")
    powers = []
    for row in values:
        _, period, power = tapered_power(row)
        powers.append(power)
    average = np.mean(powers, axis=0)
    non_dc = np.isfinite(period) & (period > 0)
    total = average[non_dc].sum()
    weights = average[non_dc] / max(total, EPS)
    out = {
        "daily_power_entropy": float(-np.sum(weights[weights > 0] * np.log(weights[weights > 0])) / np.log(len(weights))),
        "daily_power_concentration": float(average[non_dc].max() / max(total, EPS)),
        "daily_power_total": float(total),
    }
    for number, (low, high) in enumerate(bands, start=1):
        mask = band_mask(period, low, high)
        out[f"daily_power_band{number}"] = float(average[mask].sum() / max(total, EPS))
    return out


def fourier_lowpass_profile(history_volume, minimum_period=5.0):
    """Causal expected minute-volume profile retaining only periods >= minimum_period.

    It is the H1 economic replacement for the existing seasonal-volume profile.
    No frequency is chosen from strategy returns. Negative reconstruction values are
    clipped and rescaled to preserve the prior mean daily volume.
    """
    values = np.asarray(history_volume, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("low-pass profile requires a finite day x minute matrix")
    profile = values.mean(axis=0)
    frequency = np.fft.rfftfreq(len(profile), d=1.0)
    period = np.divide(1.0, frequency, out=np.full_like(frequency, np.inf), where=frequency > 0)
    transformed = np.fft.rfft(profile)
    transformed[(period < minimum_period)] = 0.0
    fitted = np.fft.irfft(transformed, n=len(profile)).real
    fitted = np.clip(fitted, 0.0, None)
    if fitted.sum() <= 0:
        return profile.copy()
    return fitted * profile.sum() / fitted.sum()


def causal_mpf_cumulative(volume, profile_days=PROFILE_DAYS):
    """Prior-day-only MPF expected cumulative minute volume for each session."""
    values = np.asarray(volume, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("causal MPF requires a finite day x minute volume matrix")
    out = np.full_like(values, np.nan)
    for index in range(len(values)):
        if index < profile_days:
            continue
        out[index] = np.cumsum(fourier_lowpass_profile(values[index - profile_days:index]))
    return out


def signed_volume_proxies(open_, high, low, close, volume, previous_close=None):
    """OHLCV directional-volume proxies; CLV zero-range bars become zero and flag True."""
    open_, high, low, close, volume = (_as_1d(x) for x in (open_, high, low, close, volume))
    if previous_close is None:
        previous_close = np.r_[open_[0], close[:-1]]
    previous_close = _as_1d(previous_close)
    if not all(len(x) == len(close) for x in (open_, high, low, volume, previous_close)):
        raise ValueError("proxy inputs have unequal lengths")
    sign_oc = np.sign(close - open_)
    sign_cc = np.sign(close - previous_close)
    width = high - low
    zero_range = ~np.isfinite(width) | (width <= 0)
    clv = np.divide(2 * close - high - low, width, out=np.zeros_like(close), where=~zero_range)
    return {
        "sv_oc": volume * sign_oc,
        "sv_cc": volume * sign_cc,
        "sv_clv": volume * clv,
        "clv_zero_range": zero_range.astype(int),
    }


def _band_projection(x, band):
    """Fixed-frequency least-squares bandpass reconstruction without endpoint taper bias."""
    x = linear_detrend(x)
    length = len(x)
    frequency = np.fft.rfftfreq(length, d=1.0)
    period = np.divide(1.0, frequency, out=np.full_like(frequency, np.inf), where=frequency > 0)
    indices = np.flatnonzero(band_mask(period, *band))
    if not len(indices):
        return np.zeros(length), 0.0
    time = np.arange(length, dtype=float)
    columns = []
    for index in indices:
        angular = 2.0 * np.pi * frequency[index]
        columns.extend((np.cos(angular * time), np.sin(angular * time)))
    design = np.column_stack(columns)
    fitted = design @ np.linalg.lstsq(design, x, rcond=None)[0]
    _, _, power = tapered_power(x)
    total = power[1:].sum()
    energy = power[indices].sum() / max(total, EPS)
    return fitted, float(energy)


def _entropy_from_sign(x):
    signs = np.sign(x)
    nonzero = signs[signs != 0]
    if not len(nonzero):
        return 1.0
    p_plus = (nonzero > 0).mean()
    p_minus = 1.0 - p_plus
    value = 0.0
    for probability in (p_plus, p_minus):
        if probability > 0:
            value -= probability * np.log(probability)
    return float(value / np.log(2.0))


def signed_band_features(proxy, direction, bands=BANDS):
    """Legacy band-component statistics, not direct cumulative order-flow measures.

    ``bandN_net_flow`` is the last fitted band-pass component value. The
    persistence/autocorrelation/entropy fields describe component signs across
    the window, so their names are retained only for frozen-output compatibility.
    See docs/FEATURE_DEFINITIONS_spectral_breakout.md.
    """
    x = _as_1d(proxy)
    outputs, current, energy = {}, [], []
    for number, band in enumerate(bands, start=1):
        component, band_energy = _band_projection(x, band)
        # Compatibility names: ``net`` is the component endpoint, not a window sum.
        net = float(component[-1])
        gross = float(np.abs(component).sum())
        signs = np.sign(component)
        valid = signs[:-1] != 0
        autocorrelation = float(np.mean(signs[1:][valid] * signs[:-1][valid])) if valid.any() else 0.0
        outputs.update({
            f"band{number}_net_flow": net,
            f"band{number}_gross_flow": gross,
            f"band{number}_energy": band_energy,
            f"band{number}_signed_flow_ratio": net / max(gross / len(component), EPS),
            f"band{number}_directional_persistence": float(direction * np.mean(np.sign(component))),
            f"band{number}_sign_autocorr": autocorrelation,
            f"band{number}_sign_entropy": _entropy_from_sign(component),
        })
        current.append(net)
        energy.append(band_energy)
    current, energy = np.asarray(current), np.asarray(energy)
    agreement = (direction * np.sign(current) > 0).astype(float)
    outputs["directional_agreement"] = float(np.average(agreement, weights=np.maximum(energy, EPS)))
    absolute_weight = np.maximum(energy * np.abs(current), EPS)
    outputs["directional_agreement_weighted"] = float(np.average(agreement, weights=absolute_weight))
    outputs["sign_entropy_mean"] = float(np.mean([outputs[f"band{i}_sign_entropy"] for i in range(1, len(bands) + 1)]))
    return outputs


def trailing_vwap_features(high, low, close, volume, direction, windows=(5, 15, 30)):
    high, low, close, volume = (_as_1d(x) for x in (high, low, close, volume))
    typical = (high + low + close) / 3.0
    out = {}
    for window in windows:
        if len(close) < window:
            out.update({f"vwap{window}_distance": np.nan, f"vwap{window}_slope": np.nan,
                        f"vwap{window}_alignment": np.nan})
            continue
        weights = volume[-window:]
        vwap = float(np.sum(typical[-window:] * weights) / max(weights.sum(), EPS))
        series = np.cumsum(typical[-window:] * weights) / np.maximum(np.cumsum(weights), EPS)
        slope = float((series[-1] - series[0]) / max(abs(series[0]), EPS))
        out[f"vwap{window}_distance"] = float(direction * (close[-1] / vwap - 1.0))
        out[f"vwap{window}_slope"] = float(slope)
        out[f"vwap{window}_alignment"] = float(direction * np.sign(slope))
    return out


def price_interaction_features(volume, close, direction, bands=BANDS):
    volume, close = _as_1d(volume), _as_1d(close)
    returns = np.diff(np.log(close), prepend=np.log(close[0]))
    volume_detrended = linear_detrend(volume)
    return_detrended = linear_detrend(returns)
    _, period, volume_power = tapered_power(volume)
    _, _, return_power = tapered_power(returns)
    cross = np.fft.rfft(volume_detrended * hann(len(volume_detrended), sym=False)) * np.conj(
        np.fft.rfft(return_detrended * hann(len(return_detrended), sym=False)))
    out = {
        "volume_weighted_momentum": float(direction * np.sum(volume * returns) / max(volume.sum(), EPS)),
        "price_impact_proxy": float(direction * returns.sum() / max(np.abs(volume_detrended).sum(), EPS)),
        "absorption_proxy": float(np.log1p(volume.sum()) - np.log(max(abs(returns.sum()), EPS))),
    }
    for number, band in enumerate(bands, start=1):
        mask = band_mask(period, *band)
        numerator = abs(cross[mask].sum()) ** 2
        denominator = volume_power[mask].sum() * return_power[mask].sum()
        out[f"band{number}_volume_return_coherence"] = float(numerator / max(denominator, EPS))
        out[f"band{number}_cross_phase_lag"] = float(np.angle(cross[mask].sum())) if mask.any() else np.nan
    return out


def multi_scale_features(open_, high, low, close, volume, direction, history_volume, previous_close=None):
    """Feature families for one event, all inputs ending before its decision minute."""
    values = [_as_1d(x) for x in (open_, high, low, close, volume)]
    if len(close) != WINDOW_MINUTES:
        raise ValueError(f"expected {WINDOW_MINUTES} trailing completed minute bars")
    if np.asarray(history_volume).shape[0] < PROFILE_DAYS:
        raise ValueError("requires twenty prior daily volume profiles")
    out = {}
    out.update({f"mean_profile_{key}": value for key, value in mean_profile_spectrum(history_volume).items()})
    out.update(average_daily_power_spectrum(history_volume))
    proxies = signed_volume_proxies(*values, previous_close=previous_close)
    for name in ("sv_oc", "sv_cc", "sv_clv"):
        out.update({f"{name}_{key}": value for key, value in signed_band_features(proxies[name], direction).items()})
    out["clv_zero_range_count"] = int(proxies["clv_zero_range"].sum())
    out.update(trailing_vwap_features(high, low, close, volume, direction))
    out.update(price_interaction_features(volume, close, direction))
    return out
