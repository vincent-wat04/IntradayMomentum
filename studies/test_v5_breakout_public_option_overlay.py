"""Pure construction tests for v5-entry public option overlays."""
from __future__ import annotations

import os
os.environ.setdefault("ETFT_DATA", "/projects/sandbox/data")

import pandas as pd

from v5_breakout_public_option_overlay import noise_levels, select_atm, select_credit


class Bars:
    def __init__(self):
        index = pd.bdate_range("2024-01-02", periods=10)
        self.days = index
        self.day_open = pd.Series(100.0, index=index)
        self.prev_close_adj = pd.Series(100.0, index=index)
        close = pd.DataFrame(100.0, index=index, columns=["10:00", "10:30"])
        close.iloc[:-1, close.columns.get_loc("10:30")] = 101.0
        self.c = close


def test_noise_band_uses_only_prior_same_clock_moves_and_s3():
    upper, lower = noise_levels(Bars(), Bars().days[-1], "10:30", 2)
    # Prior same-clock move is |101/100-1|=1%, so s3=2 gives a 2% band.
    assert abs(upper - 102) < 1e-12
    assert abs(lower - 98) < 1e-12


def test_credit_strike_anchors_to_the_opposite_band_and_atm_is_nearest():
    paths = {(99, "PUT"): None, (98, "PUT"): None, (97, "PUT"): None, (103, "CALL"): None, (104, "CALL"): None,
             (100, "CALL"): None, (101, "CALL"): None}
    assert select_credit(paths, 1, 102, 98.2, 1) == (98, 97, "PUT")
    assert select_credit(paths, -1, 102.4, 98, 1) == (103, 104, "CALL")
    assert select_atm(paths, 1, 100.6) == (101, "CALL")
