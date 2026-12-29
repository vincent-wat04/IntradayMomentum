"""Invariants for the canonical actual-v5 phase-0 event dataset."""
from __future__ import annotations

import os
os.environ.setdefault("ETFT_DATA", "/projects/sandbox/data")
os.environ.setdefault("HF_DATA", "/projects/sandbox/data_hf")

from pathlib import Path

import pandas as pd

import r2_rules_study as RR
from event_calendar import FOMC_DECISION
from etft.intraday.bars import load_bars
from spectral_event_dataset import TAB, assert_no_future_context


def events():
    path = TAB / "spectral_breakout_events.csv"
    assert path.exists(), "run studies/spectral_event_dataset.py before this integration test"
    return pd.read_csv(path, parse_dates=["trading_date", "check_timestamp", "entry_timestamp"])


def test_event_ids_are_unique_and_use_phase_zero_schedule():
    data = events()
    assert data.event_id.is_unique
    assert (data.phase == 0).all()
    assert set(data.check_timestamp.dt.strftime("%H:%M")).issubset(
        {"10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00", "14:30", "15:00"}
    )


def test_entry_timestamp_is_next_minute_actual_fill_and_actual_state_is_flat():
    data = events()
    assert (data.entry_timestamp == data.check_timestamp + pd.Timedelta(minutes=1)).all()
    assert data.actual_position_eligible.all()
    assert (data.position_state_before == "flat").all()
    assert (data.ffa_keep == 1.0).all()


def test_entry_direction_matches_the_s3_adjusted_actual_noise_band():
    data = events()
    long = data.direction == 1
    short = data.direction == -1
    assert (data.loc[long, "decision_price"] > data.loc[long, "upper_band"]).all()
    assert (data.loc[short, "decision_price"] < data.loc[short, "lower_band"]).all()


def test_future_minute_poison_does_not_change_event_context():
    data = events()
    bars = load_bars("QQQ")
    _, s3, _ = RR.band_multipliers(bars)
    assert_no_future_context(bars, data.iloc[-1], s3)


def test_feature_ready_ablation_uses_one_common_event_population():
    features = pd.read_csv(TAB / "spectral_breakout_event_features.csv")
    ablation = pd.read_csv(TAB / "spectral_breakout_ablation.csv")
    ready = features[(features.feature_ready == True) & features.r30m.notna()]
    # OOF rows begin only once the expanding training set is large enough; every
    # M0--M8 model must nevertheless receive exactly the same OOF event count.
    assert ready.event_id.is_unique
    assert ablation[ablation.target.eq("r30m")].events.nunique() == 1


def test_economic_candidate_audit_preserves_fomc_late_only_branch():
    audit = pd.read_csv(TAB / "spectral_breakout_economic_events.csv", parse_dates=["trading_date"])
    fomc = set(pd.DatetimeIndex(FOMC_DECISION))
    assert not (audit.v5_branch.eq("normal") & audit.trading_date.isin(fomc)).any()
    assert not (audit.v5_branch.eq("fomc_late") & ~audit.trading_date.isin(fomc)).any()
