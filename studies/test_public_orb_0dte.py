"""Rules tests for the public ORB replay. No market-data I/O."""
from __future__ import annotations

import os
os.environ.setdefault("ETFT_DATA", "/projects/sandbox/data")

from datetime import datetime

import pandas as pd

from public_orb_0dte_replay import first_breakout, managed_exit_clock, opening_range, option_fee, wing_width


def bars():
    rows = []
    price = 100.0
    for minute in range(9 * 60 + 31, 12 * 60 + 1):
        clock = f"{minute // 60:02d}:{minute % 60:02d}"
        high = price + (2 if clock == "10:40" else 0.2)
        low = price - (2 if clock == "11:00" else 0.2)
        rows.append(dict(time_key=datetime(2024, 1, 2, minute // 60, minute % 60), clock=clock, open=price, high=high, low=low, close=price))
    return pd.DataFrame(rows)


def test_opening_range_excludes_later_breakout():
    high, low, open_ = opening_range(bars(), "10:30")
    assert open_ == 100
    assert high < 102 and low > 98


def test_breakout_is_next_completed_bar_and_ambiguous_bar_is_rejected():
    day = bars()
    signal, direction = first_breakout(day, "10:30", 100.2, 99.8)
    assert direction == "up" and signal.clock == "10:40"
    ambiguous = day.copy()
    ambiguous.loc[ambiguous.clock == "10:40", ["high", "low"]] = [103, 97]
    assert first_breakout(ambiguous, "10:30", 100.2, 99.8) == (None, "ambiguous_bar")


def test_touch_exit_uses_the_next_minute_and_hold_does_not():
    day = bars()
    assert managed_exit_clock(day, "10:41", 100, "down", "15:50", "hold") == "15:50"
    # 11:00 low is 98, so a short put at 99 is touched and exits at 11:01.
    assert managed_exit_clock(day, "10:41", 99, "up", "15:50", "touch") == "11:01"
    assert wing_width(400, 0.003) == 1
    assert wing_width(500, 0.003) == 2
    assert option_fee(1, 1.0, True, "moomoo_non_us") > option_fee(1, 1.0, True, "ibkr_like") > 0
