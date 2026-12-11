"""Aggregate mdrec aggressive trades into sweeps (one aggressive parent decision = one event).

A sweep = a maximal run of consecutive same-direction (BUY or SELL) aggressive trades whose gaps are
below gap_s, on one asset. This mirrors the svt HK sweep definition (one aggressive decision, not one
print) and brings the ~150k raw aggressive trades/day down to a point process a Hawkes can model, which
is the right object for order-flow self/cross-excitation. NEUTRAL prints are dropped.

Returns per-day, per-direction sweep START times on a within-day seconds clock, plus a day-offset
concatenation so a pooled multivariate fit never pairs events across different sessions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantkit.data import mdrec

GAP_S = 0.5          # 同向主动单间隔 < 0.5s 归为一个 sweep
DAY_GAP = 1_000_000.0


def sweep_times(code: str, side: str, gap_s: float = GAP_S):
    """Return dict day -> array of sweep-start times (within-day seconds) for the given aggressor side."""
    tk = mdrec.ticks(code)
    tk = tk[tk.direction == side].copy()
    tk["ts"] = pd.to_datetime(tk["ts"])
    out = {}
    for d, g in tk.groupby("day"):
        g = g.sort_values("ts")
        day_open = pd.Timestamp(f"{d} 09:30:00")
        t = (g["ts"] - day_open).dt.total_seconds().to_numpy()
        if len(t) < 2:
            continue
        gap = np.diff(t)
        new = np.concatenate([[True], gap > gap_s])   # a sweep starts after a gap > gap_s
        out[d] = t[new]
    return out


def pooled(streams: dict) -> tuple[np.ndarray, float]:
    """Concatenate per-day start times with a large per-day offset. streams: day->times.
    Returns (sorted global times, total T)."""
    days = sorted(streams)
    allt = []
    for i, d in enumerate(days):
        allt.append(streams[d] + i * DAY_GAP)
    return (np.sort(np.concatenate(allt)) if allt else np.array([])), len(days) * DAY_GAP
