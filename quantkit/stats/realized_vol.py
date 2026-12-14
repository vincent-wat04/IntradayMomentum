"""High-frequency realized-volatility estimators from intraday bars, for improving the sizing vol forecast.

Deployed v5 sizes the Sleeve by e_vt = min(4, 0.02/sigma14), sigma14 = 14d std of daily close-to-close
returns (studies/audit/reimpl_noise.daily_sigma) — a coarse, jump-contaminated, symmetric estimate that
uses one observation per day. This module builds the standard intraday estimators that the realized-vol
literature shows forecast next-day vol better:

  RV   realized variance        = sum of r_i^2            (r_i = intraday log returns at `step` minutes)
  BV   bipower variation        = (pi/2)*(n/(n-1))*sum |r_i||r_{i-1}|   (jump-robust continuous part)
  JV   jump variation           = max(RV - BV, 0)
  RSV+ / RSV-  realized semivariance = sum r_i^2 over up / down returns  (Barndorff-Nielsen; Patton-Sheppard
               show RSV- forecasts future vol better than RV — downside drives persistence)

All are per trading day, computed from RTH minute bars subsampled to `step` minutes (5 by default, the
standard microstructure-noise/variance tradeoff). Returns a daily DataFrame; everything is causal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_estimators(min1: pd.DataFrame, step: int = 5) -> pd.DataFrame:
    """min1: 1-min bars with a datetime index (or 'time_key' col) and a 'close' col. Returns per-day
    RV, BV, JV, RSV_up, RSV_dn, n_ret, plus c2c_ret (close-to-close daily log return) and realized vol rvol=sqrt(RV)."""
    df = min1.copy()
    if "time_key" in df.columns:
        df = df.set_index(pd.to_datetime(df["time_key"]))
    df = df[["close"]].dropna()
    df["date"] = df.index.normalize()
    rows = []
    daily_close = {}
    for d, g in df.groupby("date"):
        c = g["close"].to_numpy()
        daily_close[d] = c[-1]
        # subsample to `step` minutes by taking every step-th bar
        cs = c[::step]
        if len(cs) < 5:
            continue
        r = np.diff(np.log(cs))
        rv = float(np.sum(r * r))
        n = len(r)
        bv = float((np.pi / 2) * (n / (n - 1)) * np.sum(np.abs(r[1:]) * np.abs(r[:-1]))) if n > 1 else np.nan
        jv = max(rv - bv, 0.0) if np.isfinite(bv) else np.nan
        rsv_up = float(np.sum(r[r > 0] ** 2)); rsv_dn = float(np.sum(r[r < 0] ** 2))
        rows.append(dict(date=d, RV=rv, BV=bv, JV=jv, RSV_up=rsv_up, RSV_dn=rsv_dn, n_ret=n))
    out = pd.DataFrame(rows).set_index("date").sort_index()
    dc = pd.Series(daily_close).sort_index()
    out["c2c_ret"] = np.log(dc / dc.shift(1)).reindex(out.index)
    out["rvol"] = np.sqrt(out["RV"])
    return out


def sigma14_c2c(est: pd.DataFrame, win: int = 14) -> pd.Series:
    """Deployed baseline: 14d rolling std of daily close-to-close returns, shift 1 (known pre-open)."""
    return est["c2c_ret"].rolling(win, min_periods=max(5, win // 2)).std().shift(1)
