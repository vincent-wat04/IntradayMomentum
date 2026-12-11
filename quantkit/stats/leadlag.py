"""Lead-lag between two irregularly-sampled tick price series: Hayashi-Yoshida cross-correlation.

Hayashi & Yoshida (2005) covariance estimator for two series observed at different, irregular,
unsynchronized times avoids both the bid-ask-bounce and the Epps-effect downward bias that a naive
fixed-grid resample introduces. The textbook definition sums r^X_i * r^Y_j over every pair of
(X interval, Y interval) whose time intervals overlap. This module uses the standard equivalent
computational shortcut: that double sum telescopes to

    Cov_HY = sum_i  r^X_i * ( Y_prevtick(b_i) - Y_prevtick(a_i) )

where (a_i, b_i] is the i-th X interval and Y_prevtick(t) is the last observed Y price at or
before t (previous-tick interpolation). This is O(n log m) via searchsorted instead of O(n*m).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def prevtick(times_y: np.ndarray, prices_y: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    """Last observed Y price at or before each query time. NaN where query_t is before the first tick."""
    idx = np.searchsorted(times_y, query_t, side="right") - 1
    out = np.full(len(query_t), np.nan)
    ok = idx >= 0
    out[ok] = prices_y[idx[ok]]
    return out


def hy_covariance(tX: np.ndarray, pX: np.ndarray, tY: np.ndarray, pY: np.ndarray, lag: float = 0.0) -> float:
    """lag > 0 means "Y lags X by `lag` seconds" (X leads): Y(t) ~ X(t - lag), so the lookup lines
    up Y at (t + lag) with X's own clock t. Sign convention verified against a synthetic
    known-lag series in the study script's self-test before use on real data (see
    docs/PROPOSAL_tqqq_leadlag_exec.md — this is the oracle check for this estimator).
    Returns the raw HY covariance (not normalized); use hy_lead_lag_profile for correlation."""
    a, b = tX[:-1], tX[1:]
    rX = np.diff(np.log(pX))
    Ya = prevtick(tY, pY, a + lag)
    Yb = prevtick(tY, pY, b + lag)
    ok = np.isfinite(Ya) & np.isfinite(Yb)
    if ok.sum() < 2:
        return np.nan
    dY = np.log(Yb[ok]) - np.log(Ya[ok])
    return float(np.sum(rX[ok] * dY))


def realized_variance(p: np.ndarray) -> float:
    r = np.diff(np.log(p))
    return float(np.sum(r * r))


@dataclass
class LeadLagResult:
    lags: np.ndarray
    corr: np.ndarray           # HY correlation at each lag (positive lag = Y shifted to lag X; see hy_covariance)

    @property
    def best_lag(self) -> float:
        return float(self.lags[np.nanargmax(np.abs(self.corr))])

    @property
    def best_corr(self) -> float:
        return float(self.corr[np.nanargmax(np.abs(self.corr))])


def hy_lead_lag_profile(tX: np.ndarray, pX: np.ndarray, tY: np.ndarray, pY: np.ndarray,
                         lags: np.ndarray) -> LeadLagResult:
    rvx, rvy = realized_variance(pX), realized_variance(pY)
    denom = np.sqrt(rvx * rvy)
    corr = np.array([hy_covariance(tX, pX, tY, pY, lag=l) / denom if denom > 0 else np.nan for l in lags])
    return LeadLagResult(lags=lags, corr=corr)
