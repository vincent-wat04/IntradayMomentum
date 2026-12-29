"""Canonical actual-v5 phase-0 Noise-Band breakout event dataset.

This is the only event universe for spectral_breakout_v2. It uses actual phase-0
state-machine fills: s3-adjusted entry bands, FFA skip, FOMC late-only branch,
reentry='hold', band+tail exits, and next-minute fill prices. It deliberately
creates no events at non-check minutes or for hypothetical band-outs while held.
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(HERE / "audit"), str(REPO)]

import ivol_entry_study as IE
import liquidity_inverse_study as LI
import r2_rules_study as RR
import r3_study as R3
import sizing_sigma_feed as SF
import sleeve_anatomy as SA
from audit import reimpl_noise as RI
from etft.intraday.bars import load_bars
from event_calendar import FOMC_DECISION

TAB = REPO / "outputs" / "tables"


def phase0_fills(b, inputs, s3):
    """Run the actual phase-0 normal/FOMC state machine and annotate its branch."""
    skipped = set(b.days[inputs["keep"].to_numpy() == 0])
    fomc = set(pd.DatetimeIndex(FOMC_DECISION).intersection(b.days))
    normal_rr, normal = R3.SIM_E(
        b, checks=SA.chk(0), sizing="voltarget", max_lev=4.0, reentry="hold",
        half_spread=LI.HS0, commission=LI.CM0, skip_days=skipped,
        entry_mult=s3, **SA.BASE,
    )
    non_fomc = set(b.days).difference(fomc)
    fomc_rr, late = R3.SIM_E(
        b, checks=[clock for clock in SA.chk(0) if clock >= "14:30"], sizing="voltarget",
        max_lev=4.0, reentry="hold", half_spread=0.005, commission=0.0045,
        skip_days=skipped.union(non_fomc), entry_mult=s3, **SA.BASE,
    )
    normal = normal.copy(); late = late.copy()
    if len(normal):
        normal["day"] = pd.to_datetime(normal.day)
        normal = normal[~normal.day.isin(fomc)].copy()
        normal["v5_branch"] = "normal"
    if len(late):
        late["day"] = pd.to_datetime(late.day)
        late = late[late.day.isin(fomc)].copy()
        late["v5_branch"] = "fomc_late"
    fills = pd.concat([normal, late], ignore_index=True).sort_values(["day", "clock"]).reset_index(drop=True)
    return fills, normal_rr, fomc_rr


def causal_context(b, day, clock, s3, activity, sigma):
    """Return fields known at a completed decision bar, with no later minute used."""
    columns = list(b.c.columns)
    index = columns.index(clock)
    day_index = int(np.where(b.days == day)[0][0])
    high_ref = max(float(b.day_open.loc[day]), float(b.prev_close_adj.loc[day]))
    low_ref = min(float(b.day_open.loc[day]), float(b.prev_close_adj.loc[day]))
    s = float(sigma.loc[day, clock])
    multiplier = float(s3.loc[day, clock])
    upper = high_ref * (1.0 + s * multiplier)
    lower = low_ref * (1.0 - s * multiplier)
    cvol = float(activity["cvol"][day_index, index])
    svol = float(activity["svol"][day_index, index])
    crv = float(activity["cRV"][day_index, index])
    srv = float(activity["S_rv"][day_index, index])
    return dict(
        decision_price=float(b.c.loc[day, clock]), sigma_clock=s, s3=multiplier,
        upper_band=upper, lower_band=lower, cumulative_volume=cvol,
        seasonal_cumulative_volume=svol, rvol=(cvol / svol if svol > 0 else np.nan),
        cumulative_rv=crv, seasonal_cumulative_rv=srv,
        rv_ratio=(crv / srv if srv > 0 else np.nan),
    )


def causal_activity(b):
    """Existing v5 s3 inputs, retained explicitly for event audit fields."""
    volume = np.nan_to_num(b.v.to_numpy(float), nan=0.0)
    cumulative_volume = np.cumsum(volume, axis=1)
    seasonal_volume = IE._season(cumulative_volume)
    close = b.c.ffill(axis=1).to_numpy(float)
    arrays = IE.day_arrays(close, b.day_open.to_numpy(float))
    return dict(cvol=cumulative_volume, svol=seasonal_volume, **arrays)


def pair_entries(fills, b, inputs, s3):
    """Pair actual state-machine ENTRY fills with their first corresponding exit."""
    sigma = RI.sigma_profile(b.c, b.day_open, lookback=14)
    activity = causal_activity(b)
    fomc = set(pd.DatetimeIndex(FOMC_DECISION).intersection(b.days))
    rows = []
    for day, group in fills.groupby("day", sort=True):
        current = None
        sequence = 0
        for fill in group.itertuples(index=False):
            kind = str(fill.kind)
            if kind.startswith("ENTRY"):
                if current is not None:
                    raise AssertionError(f"unpaired entry before exit: {day} {fill.clock}")
                sequence += 1
                side = 1 if float(fill.shares) > 0 else -1
                context = causal_context(b, day, fill.clock, s3, activity, sigma)
                decision_ts = pd.Timestamp(f"{day.date()} {fill.clock}:00")
                current = dict(
                    event_id=f"{day:%Y%m%d}_p0_{fill.clock.replace(':', '')}_{sequence}",
                    trading_date=day, phase=0, check_timestamp=decision_ts,
                    entry_timestamp=decision_ts + pd.Timedelta(minutes=1),
                    direction=side, entry_price=float(fill.price), entry_shares=float(fill.shares),
                    entry_commission=float(fill.commission), entry_sequence=sequence,
                    position_state_before="flat", actual_position_eligible=True,
                    ffa_keep=float(inputs["keep"].loc[day]), skip_monday=bool(day.dayofweek == 0),
                    is_fomc=bool(day in fomc), v5_branch=str(fill.v5_branch), **context,
                )
                current["breakout_distance"] = side * (
                    current["decision_price"] - (current["upper_band"] if side > 0 else current["lower_band"])
                ) / current["decision_price"]
                continue
            if current is None:
                continue
            exit_ts = pd.Timestamp(f"{day.date()} {fill.clock}:00")
            if kind != "MOC":
                exit_ts += pd.Timedelta(minutes=1)
            gross = current["entry_shares"] * (float(fill.price) - current["entry_price"])
            cost = current["entry_commission"] + float(fill.commission)
            rows.append({
                **current, "actual_exit_timestamp": exit_ts, "actual_exit_price": float(fill.price),
                "actual_exit_kind": kind, "actual_exit_commission": float(fill.commission),
                "actual_signal_pnl": gross - cost,
                "actual_signal_return": (gross - cost),
            })
            current = None
        if current is not None:
            raise AssertionError(f"unpaired entry at session end: {day}")
    events = pd.DataFrame(rows).sort_values(["trading_date", "entry_timestamp", "event_id"]).reset_index(drop=True)
    if events.event_id.duplicated().any():
        raise AssertionError("duplicate canonical event_id")
    return events


def build_canonical_events():
    b = load_bars("QQQ")
    inputs = SF.build_inputs(b)
    _, s3, _ = RR.band_multipliers(b)
    fills, _, _ = phase0_fills(b, inputs, s3)
    events = pair_entries(fills, b, inputs, s3)
    return events, fills, b


def assert_no_future_context(b, event, s3):
    """Mechanically prove the band/RVOL fields ignore bars after the decision minute."""
    baseline_activity = causal_activity(b)
    baseline_sigma = RI.sigma_profile(b.c, b.day_open, lookback=14)
    baseline = causal_context(b, event.trading_date, event.check_timestamp.strftime("%H:%M"), s3, baseline_activity, baseline_sigma)
    poisoned = copy.copy(b)
    columns = list(poisoned.c.columns)
    position = columns.index(event.check_timestamp.strftime("%H:%M"))
    for field in ("c", "h", "l", "v"):
        table = getattr(poisoned, field).copy()
        table.iloc[:, position + 1:] = table.iloc[:, position + 1:] * 1000.0 + 1.0
        setattr(poisoned, field, table)
    _, poisoned_s3, _ = RR.band_multipliers(poisoned)
    poisoned_activity = causal_activity(poisoned)
    poisoned_sigma = RI.sigma_profile(poisoned.c, poisoned.day_open, lookback=14)
    check = causal_context(poisoned, event.trading_date, event.check_timestamp.strftime("%H:%M"), poisoned_s3, poisoned_activity, poisoned_sigma)
    for key in ("decision_price", "sigma_clock", "s3", "upper_band", "lower_band", "cumulative_volume", "rvol", "cumulative_rv", "rv_ratio"):
        if not np.isclose(baseline[key], check[key], equal_nan=True):
            raise AssertionError(f"future-bar poison changed {key}")


def main():
    events, fills, b = build_canonical_events()
    if len(events):
        assert_no_future_context(b, events.iloc[-1], RR.band_multipliers(b)[1])
    TAB.mkdir(parents=True, exist_ok=True)
    events.to_csv(TAB / "spectral_breakout_events.csv", index=False)
    fills.to_csv(TAB / "spectral_breakout_phase0_fills.csv", index=False)
    print("canonical events", len(events), "days", events.trading_date.nunique())
    print(events.groupby(["v5_branch", "direction"]).size().to_string())
    print("future-data poison check: PASS")


if __name__ == "__main__":
    main()
