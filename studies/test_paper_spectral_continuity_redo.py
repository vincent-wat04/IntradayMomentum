"""Pure checks for the frozen Wu--Zhang--Dai parameter reconstruction."""
from __future__ import annotations

import os
os.environ.setdefault("HF_DATA", "/projects/sandbox/data_hf")

import numpy as np
import pandas as pd

import paper_spectral_continuity_redo as redo

from paper_spectral_continuity_redo import (
    BINS,
    N_FREQ,
    Q,
    energy_summary,
    full_session_reason,
    paper_spectrum,
    parse_tick_timestamps,
    price_returns,
    signed_imbalance,
    signed_phase_features,
)


def test_paper_frequency_grid_maps_j_to_three_second_periods():
    sample = np.full((5, BINS), 100.0)
    spectrum = paper_spectrum(sample)
    assert spectrum["j"][9] == 10
    assert spectrum["period_seconds"][9] == 300.0
    assert spectrum["period_seconds"][49] == 60.0


def test_paper_dct_recovers_injected_five_minute_energy():
    t = np.arange(BINS)
    j = 10
    # 5-minute cycle has P=2*n/j=100 three-second bins. The 201-bin q window
    # removes the slow level but leaves this oscillation available to the DCT.
    profile = 1_000.0 + 100.0 * np.cos(np.pi * j * t / N_FREQ)
    spectrum = paper_spectrum(np.tile(profile, (5, 1)))
    summary = energy_summary(spectrum)
    assert summary is not None
    assert summary["dominant_j"] == j
    assert abs(summary["dominant_period_seconds"] - 300.0) < 1e-12


def test_signed_phase_uses_paper_selected_lambda_without_reselection():
    t = np.arange(BINS)
    selected_zero_based = np.array([49, 9, 99])
    flow = 10.0 * np.cos(np.pi * 50 * t / N_FREQ)
    result = signed_phase_features(flow, entry_bin=1_500, side=1, selected_j=selected_zero_based)
    assert result is not None
    assert result["phase_design_rank"] == 7
    # Its phase forecast is nonzero despite the 60-second average being close to
    # zero for a component whose period divides that horizon.
    assert abs(result["phase_3s"]) > 0.1
    assert abs(result["phase_60s"]) < 1e-8


def test_timestamp_parser_preserves_mixed_fractional_and_whole_seconds():
    values = pd.Series(["2026-10-30 09:30:00", "2026-10-30 09:30:00.125"])
    assert parse_tick_timestamps(values).notna().all()


def test_full_session_gate_requires_rth_start_end_and_coverage():
    complete = pd.Series(np.arange(0, BINS * 3, dtype=int))
    assert full_session_reason(complete) == "ok"
    assert full_session_reason(complete[complete >= 301]).startswith("rth_starts_late")
    assert full_session_reason(complete[complete < BINS * 3 - 301]).startswith("rth_ends_early")


def test_corrupt_ticker_chunk_invalidates_the_entire_session(monkeypatch):
    monkeypatch.setattr(redo.glob, "glob", lambda pattern: ["corrupt.csv.gz"])
    def corrupt(*args, **kwargs):
        raise OSError("corrupt gzip")
    monkeypatch.setattr(redo.pd, "read_csv", corrupt)
    session, reason = redo.load_session("2026-10-20")
    assert session is None
    assert reason == "unreadable_ticker_chunk=1"


def test_signed_imbalance_uses_exactly_preentry_five_minutes():
    flow = np.zeros(BINS)
    entry = 1_000
    flow[entry - 100:entry] = 2.0
    flow[entry] = -999.0  # Future flow must not alter the entry predictor.
    assert signed_imbalance(flow, entry, side=1) == 1.0
    assert signed_imbalance(flow, 99, side=1) is None


def test_price_labels_exclude_the_entry_bin_and_reach_named_horizon():
    price = np.arange(BINS, dtype=float) + 100.0
    values = price_returns(price, entry_bin=1_000, side=1)
    assert values is not None
    assert values["r1m"] == np.log(price[1_019] / price[999])
    assert values["r5m"] == np.log(price[1_099] / price[999])
    assert values["r30m"] == np.log(price[1_599] / price[999])
