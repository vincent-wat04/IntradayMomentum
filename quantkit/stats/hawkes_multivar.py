"""Event-level cross-excitation between two assets: the tool for lead-lag at the event (jump) level.

Motivation (see docs/PROPOSAL_tqqq_leadlag_exec.md round 2): a return-level Hayashi-Yoshida
cross-correlation of QQQ/TQQQ peaks flat at lag 0, because both are driven by one dominant common
factor (NDX) and the common component swamps any directional micro-structure. The lead-lag the
execution question actually cares about lives at the *event* level: when one asset jumps, does the
other jump after a short, systematic delay? Two complementary estimators here:

1. event_cross_correlogram  — non-parametric. For an ordered pair (source A -> target B) it measures
   the rate of B events at lag tau after each A event (a neuroscience-style cross-correlogram, which
   is the empirical conditional intensity used by Bacry & Muzy 2014/2015 to recover Hawkes kernels).
   A *common signal* contributes a component symmetric in tau (both fire together); a true directional
   lead A->B adds mass at tau>0. So the ANTISYMMETRIC part, g_AB(tau) - g_AB(-tau) for tau>0, isolates
   lead-lag from the common-signal confound (arXiv:2610.19428) using only second-order event statistics.
   This is the event-level analogue of the Lead/Lag Ratio of Huth & Abergel (2014, arXiv:1111.7103).

2. fit_bivar_hawkes_full — parametric 2-D exponential Hawkes with a SEPARATE kernel per directed pair
   (its own branching ratio n[i,j] AND its own decay beta[i,j]). Unlike a one-beta-per-source model,
   this makes the *timing* asymmetry identifiable: n[T<-Q] vs n[Q<-T] is the strength asymmetry,
   1/beta[T<-Q] vs 1/beta[Q<-T] is the response-time asymmetry. Both are the lead-lag.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


# ──────────────────────────────────────────────────────────────────────────
# 1. Non-parametric event cross-correlogram (per trading day, then pooled)
# ──────────────────────────────────────────────────────────────────────────

def event_cross_correlogram(t_source: np.ndarray, t_target: np.ndarray, T: float,
                            edges: np.ndarray) -> np.ndarray:
    """Rate of target events at lag tau after each source event, minus the target baseline rate.

    t_source, t_target: event times (same clock, seconds). T: total observation length.
    edges: bin edges for tau (e.g. np.arange(-5, 5.001, 0.1)). Returns an array of length len(edges)-1:
    the baseline-corrected conditional intensity g_{A->B}(tau) = (#B in [t_A+tau, t_A+tau+dtau)) /
    (N_A * dtau) - (N_B / T). Positive = target fires more than chance at that lag after the source.
    """
    if len(t_source) == 0 or len(t_target) == 0:
        return np.full(len(edges) - 1, np.nan)
    widths = np.diff(edges)
    counts = np.zeros(len(edges) - 1)
    lo_edge, hi_edge = edges[0], edges[-1]
    for ta in t_source:
        lo = np.searchsorted(t_target, ta + lo_edge, side="left")
        hi = np.searchsorted(t_target, ta + hi_edge, side="right")
        if hi > lo:
            rel = t_target[lo:hi] - ta
            counts += np.histogram(rel, bins=edges)[0]
    baseline = len(t_target) / T          # events per second, unconditional
    return counts / (len(t_source) * widths) - baseline


def correlogram_asymmetry(g: np.ndarray, edges: np.ndarray) -> dict:
    """Decompose a cross-correlogram into its symmetric (common-signal) and antisymmetric (lead-lag)
    parts, and summarise. centers = bin midpoints. The antisymmetric integral over tau>0 is the net
    directional lead of source over target (in excess events per source event)."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    # reflect: g_rev[k] ~ g(-tau_k). Requires symmetric edges around 0.
    g_rev = g[::-1]
    sym = 0.5 * (g + g_rev)
    anti = 0.5 * (g - g_rev)
    pos = centers > 0
    net_lead = float(np.sum(anti[pos] * widths[pos]))        # >0: source leads target
    sym_peak = float(np.sum(sym[np.abs(centers) < widths.mean() * 1.5] *
                            widths[np.abs(centers) < widths.mean() * 1.5]))
    return dict(centers=centers, sym=sym, anti=anti, net_lead=net_lead, sym_peak_mass=sym_peak)


# ──────────────────────────────────────────────────────────────────────────
# 2. Parametric 2-D exponential Hawkes, separate kernel per directed pair
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class BivarHawkesFull:
    mu: np.ndarray        # (2,)
    n: np.ndarray         # (2,2) branching ratio, n[i,j] = influence of source j on target i
    beta: np.ndarray      # (2,2) decay rate per directed pair
    loglik: float
    converged: bool

    def response_time(self) -> np.ndarray:
        """Mean lag of each kernel = 1/beta (seconds). Longer = slower transmission."""
        return 1.0 / self.beta


def _bivar_full_negloglik(x, merged_t, merged_type, t_by_type, T, beta_bounds):
    mu = np.exp(x[0:2])
    n = np.exp(x[2:6]).reshape(2, 2)
    beta = np.exp(x[6:10]).reshape(2, 2)
    bmin, bmax = beta_bounds
    if np.any(n > 20) or np.any(beta > bmax) or np.any(beta < bmin):
        return 1e12
    m = len(merged_t)
    A = np.zeros((2, 2))          # A[i,j]: decayed count of source-j events, as seen by target i
    prev_t = 0.0
    log_sum = 0.0
    for k in range(m):
        dt = merged_t[k] - prev_t
        A = A * np.exp(-beta * dt)
        tgt = merged_type[k]
        lam = mu[tgt] + np.sum(n[tgt, :] * beta[tgt, :] * A[tgt, :])
        if lam <= 0:
            return 1e12
        log_sum += np.log(lam)
        A[:, tgt] += 1.0
        prev_t = merged_t[k]
    tail = 0.0
    for j in range(2):
        tj = t_by_type[j]
        for i in range(2):
            tail += n[i, j] * np.sum(1.0 - np.exp(-beta[i, j] * (T - tj)))
    return -(log_sum - mu.sum() * T - tail)


def fit_bivar_hawkes_full(t0: np.ndarray, t1: np.ndarray, T: float,
                          x0: np.ndarray | None = None,
                          beta_bounds: tuple[float, float] = (1e-4, 1e4),
                          maxiter: int = 20000) -> BivarHawkesFull:
    """Full 2-D exponential Hawkes (10 params). Index 0 and 1 are the two event streams.
    n[i,j]/beta[i,j]: effect of stream j on stream i. Cross terms n[0,1] (1->0) and n[1,0] (0->1)
    with their own decays carry the lead-lag.

    beta_bounds constrains every kernel's decay rate. With a dominant common signal, an UNCONSTRAINED
    fit (default wide bounds) tends to drive a cross-kernel's beta -> 0 (timescale of minutes), which is
    the optimizer absorbing the common factor as spurious slow 'excitation' rather than a genuine fast
    causal kernel (arXiv:2610.19428). Pass e.g. (0.05, 50) to force kernels to live at 0.02-20s, so a
    surviving cross-excitation is at least at an execution-relevant timescale."""
    t0 = np.asarray(t0, float); t1 = np.asarray(t1, float)
    merged_t = np.concatenate([t0, t1])
    merged_type = np.concatenate([np.zeros(len(t0), int), np.ones(len(t1), int)])
    order = np.argsort(merged_t, kind="mergesort")
    merged_t = merged_t[order]; merged_type = merged_type[order]
    t_by_type = [t0, t1]
    if x0 is None:
        x0 = np.log(np.concatenate([
            [max(len(t0) / T * 0.6, 1e-6), max(len(t1) / T * 0.6, 1e-6)],
            [0.3, 0.05, 0.05, 0.3],       # n: self terms larger
            [1.0, 1.0, 1.0, 1.0],          # beta
        ]))
    res = optimize.minimize(_bivar_full_negloglik, x0,
                            args=(merged_t, merged_type, t_by_type, T, beta_bounds),
                            method="Nelder-Mead",
                            options=dict(maxiter=maxiter, xatol=1e-6, fatol=1e-6))
    mu = np.exp(res.x[0:2]); n = np.exp(res.x[2:6]).reshape(2, 2); beta = np.exp(res.x[6:10]).reshape(2, 2)
    return BivarHawkesFull(mu=mu, n=n, beta=beta, loglik=-res.fun, converged=bool(res.success))
