"""Unit and anti-regression tests for v2 spectral breakout features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from quantkit.stats.spectral_breakout import (
    BANDS,
    WINDOW_MINUTES,
    average_daily_power_spectrum,
    causal_mpf_cumulative,
    fourier_lowpass_profile,
    mean_profile_spectrum,
    multi_scale_features,
    signed_volume_proxies,
)
from spectral_breakout_study import _labels, model_columns


def test_mean_profile_and_average_daily_power_are_distinct_estimators():
    time = np.arange(390)
    # Each daily profile has identical 10-minute energy but phases cancel in its mean.
    a = 100.0 + 20.0 * np.cos(2 * np.pi * time / 10.0)
    b = 100.0 - 20.0 * np.cos(2 * np.pi * time / 10.0)
    history = np.vstack([a, b] * 10)
    mean_profile = mean_profile_spectrum(history)
    daily_power = average_daily_power_spectrum(history)
    assert mean_profile["band1_energy"] < 1e-8
    assert daily_power["daily_power_band1"] > 0.1


def test_lowpass_profile_is_nonnegative_and_preserves_daily_total():
    history = np.tile(np.r_[np.full(195, 100.0), np.full(195, 200.0)], (20, 1))
    profile = fourier_lowpass_profile(history)
    assert (profile >= 0).all()
    assert np.isclose(profile.sum(), history.mean(axis=0).sum())


def test_causal_mpf_does_not_use_current_or_future_profiles():
    volume = np.tile(np.arange(1.0, 391.0), (22, 1))
    base = causal_mpf_cumulative(volume)
    poisoned = volume.copy()
    poisoned[20:] *= 1_000.0
    check = causal_mpf_cumulative(poisoned)
    assert np.allclose(base[20], check[20], equal_nan=True)
    assert np.isnan(base[19]).all()


def test_signed_proxies_handle_zero_range_without_nan():
    open_ = np.array([100.0, 100.0])
    high = np.array([101.0, 100.0])
    low = np.array([99.0, 100.0])
    close = np.array([101.0, 100.0])
    volume = np.array([10.0, 20.0])
    proxy = signed_volume_proxies(open_, high, low, close, volume)
    assert proxy["sv_oc"].tolist() == [10.0, 0.0]
    assert proxy["sv_clv"].tolist() == [10.0, 0.0]
    assert proxy["clv_zero_range"].tolist() == [0, 1]
    # A supplied pre-window close controls SV_CC at the first in-window bar.
    boundary = signed_volume_proxies(open_, high, low, close, volume, previous_close=np.array([99.0, 101.0]))
    assert boundary["sv_cc"].tolist() == [10.0, -20.0]


def test_multiscale_features_reject_missing_observations():
    values = np.ones(WINDOW_MINUTES)
    history = np.ones((20, 390))
    values[-1] = np.nan
    with pytest.raises(ValueError, match="missing"):
        multi_scale_features(values, values, values, values, values, 1, history)


def test_multiscale_features_are_finite_and_directional_agreement_is_bounded():
    time = np.arange(WINDOW_MINUTES)
    open_ = 100.0 + 0.01 * time
    close = open_ + 0.02 * np.sin(2 * np.pi * time / 8)
    high = np.maximum(open_, close) + 0.02
    low = np.minimum(open_, close) - 0.02
    volume = 1_000 + 300 * np.cos(2 * np.pi * time / 12) + 10 * time
    history = np.vstack([volume + i for i in range(20)])
    features = multi_scale_features(open_, high, low, close, volume, 1, history)
    for name in ("sv_oc_directional_agreement", "sv_cc_directional_agreement", "sv_clv_directional_agreement"):
        assert 0.0 <= features[name] <= 1.0
    assert np.isfinite(list(features.values())).all()


def test_short_mfe_mae_respect_directional_excursions():
    day = pd.Timestamp("2024-01-02")
    columns = ["10:00", "10:01", "10:02", "10:03", "10:04", "10:05", "10:06", "10:07", "10:08", "10:09", "10:10", "10:11", "10:12", "10:13", "10:14", "10:15", "10:16", "10:17", "10:18", "10:19", "10:20", "10:21", "10:22", "10:23", "10:24", "10:25", "10:26", "10:27", "10:28", "10:29", "10:30", "10:31"]
    values = np.full(len(columns), 100.0)
    bars = SimpleNamespace(
        o=pd.DataFrame([values], index=[day], columns=columns),
        h=pd.DataFrame([np.maximum(values, 105.0)], index=[day], columns=columns),
        l=pd.DataFrame([np.minimum(values, 92.0)], index=[day], columns=columns),
        last_idx=pd.Series([len(columns) - 1], index=[day]),
    )
    event = SimpleNamespace(direction=-1, entry_price=100.0)
    label = _labels(bars, event, 0, 0)
    assert np.isclose(label["mfe30"], 0.08)
    assert np.isclose(label["mae30"], -0.05)


def test_model_ablation_groups_are_disjoint_incremental_families():
    columns = [
        "s3", "breakout_distance", "sigma_clock", "ffa_keep", "is_fomc", "rvol", "check_clock",
        "mean_profile_band1_energy", "daily_power_band1", "sv_oc_band1_net_flow", "sv_oc_band1_gross_flow",
        "sv_oc_band1_energy", "sv_oc_band1_signed_flow_ratio", "sv_oc_directional_agreement",
        "sv_oc_directional_agreement_weighted", "sv_oc_sign_entropy_mean", "sv_oc_entropy_x_da",
        "sv_oc_band1_directional_persistence", "sv_oc_band1_sign_autocorr", "clv_zero_range_count",
        "vwap5_distance", "volume_weighted_momentum", "band1_volume_return_coherence", "band1_cross_phase_lag",
    ]
    frame = pd.DataFrame({column: np.ones(10) for column in columns})
    groups = model_columns(frame)
    assert all(len(value) == len(set(value)) for value in groups.values())
    assert "sv_oc_directional_agreement" not in groups["M3"]
    assert "sv_oc_directional_agreement" in groups["M4"]
    assert "sv_oc_sign_entropy_mean" not in groups["M4"]
    assert "sv_oc_entropy_x_da" in groups["M5"]
