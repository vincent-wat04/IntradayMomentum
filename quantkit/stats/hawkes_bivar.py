"""Bivariate (buy/sell) mutually-exciting Hawkes on sweep streams — faithful port of the svt engine's
svt/indicators/hawkes.py:fit_bivariate (the HK L2 tracker that produced the data). Reused verbatim so
this analysis matches the production estimator rather than a re-derivation.

Two streams (buy sweeps, sell sweeps) with a 2x2 excitation matrix and ONE shared decay beta:

  lambda_b(t) = mu_b + sum_buys  a_bb e^{-B(t-ti)} + sum_sells a_bs e^{-B(t-tj)}
  lambda_s(t) = mu_s + sum_buys  a_sb e^{-B(t-ti)} + sum_sells a_ss e^{-B(t-tj)}

a_XY = influence of a Y event on the X intensity. Branching matrix eta = a / B.
The process is stationary iff the spectral radius (largest |eigenvalue|) of eta is < 1 — that radius is
the multivariate generalisation of the univariate branching ratio. Events carry size marks (board lots):
a weighted event contributes w*a to excitation (standard linear-mark model).

Shared beta (not per-pair) because 7 params fit reliably on a few hundred events and 10 do not — svt tried
per-pair and the fits were seed-unstable. Stated so the assumption is visible.
"""
from __future__ import annotations

from math import exp, isfinite, log

import numpy as np

MIN_EVENTS = 60


def _nelder_mead(f, x0, step=0.4, iters=600, tol=1e-7):
    n = x0.size
    sim = np.array([x0] + [x0 + step * np.eye(n)[i] for i in range(n)])
    val = np.array([f(p) for p in sim])
    for _ in range(iters):
        o = np.argsort(val); sim, val = sim[o], val[o]
        if abs(val[-1] - val[0]) < tol:
            break
        cen = sim[:-1].mean(0)
        xr = cen + (cen - sim[-1]); fr = f(xr)
        if fr < val[0]:
            xe = cen + 2.0 * (cen - sim[-1]); fe = f(xe)
            sim[-1], val[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < val[-2]:
            sim[-1], val[-1] = xr, fr
        else:
            xc = cen + 0.5 * (sim[-1] - cen); fc = f(xc)
            if fc < val[-1]:
                sim[-1], val[-1] = xc, fc
            else:
                sim = sim[0] + 0.5 * (sim - sim[0]); val = np.array([f(p) for p in sim])
    return sim[int(np.argmin(val))]


def _bivar_nll(params, times, is_sell, weights, T):
    p = [(-30.0 if v < -30.0 else (30.0 if v > 30.0 else v)) for v in params]
    mu_b, mu_s, a_bb, a_bs, a_sb, a_ss, beta = (exp(v) for v in p)
    if beta <= 0 or mu_b <= 0 or mu_s <= 0:
        return 1e12
    log_sum = 0.0; A_b = 0.0; A_s = 0.0; prev = times[0]
    try:
        for i in range(times.size):
            dt = times[i] - prev
            if dt > 0:
                dec = exp(-beta * dt); A_b *= dec; A_s *= dec
            prev = times[i]
            if is_sell[i]:
                lam = mu_s + a_sb * A_b + a_ss * A_s
            else:
                lam = mu_b + a_bb * A_b + a_bs * A_s
            if lam <= 0:
                return 1e12
            log_sum += log(lam)
            if is_sell[i]:
                A_s += weights[i]
            else:
                A_b += weights[i]
        with np.errstate(over="ignore", invalid="ignore"):
            tail = 1.0 - np.exp(-beta * (T - times))
            wb = float(np.sum(weights[~is_sell] * tail[~is_sell]))
            ws = float(np.sum(weights[is_sell] * tail[is_sell]))
        comp = mu_b * T + mu_s * T + (a_bb + a_sb) / beta * wb + (a_bs + a_ss) / beta * ws
    except (OverflowError, ValueError):
        return 1e12
    v = -(log_sum - comp)
    return v if isfinite(v) else 1e12


def fit_bivariate(times_us, is_sell, weights=None) -> dict:
    t_us = np.asarray(times_us, float); sell = np.asarray(is_sell, bool)
    w = np.ones(t_us.size) if weights is None else np.asarray(weights, float)
    if t_us.size < MIN_EVENTS:
        return {"ok": False}
    t = (t_us - t_us[0]) / 1e6; T = float(t[-1]) or 1.0
    n_b = int((~sell).sum()); n_s = int(sell.sum())
    if n_b < 10 or n_s < 10:
        return {"ok": False}
    x0 = np.log(np.array([max(n_b / T, 1e-6) * 0.5, max(n_s / T, 1e-6) * 0.5, 0.3, 0.1, 0.1, 0.3, 1.0]))
    best = np.clip(_nelder_mead(lambda p: _bivar_nll(p, t, sell, w, T), x0), -30, 30)
    mu_b, mu_s, a_bb, a_bs, a_sb, a_ss, beta = (float(v) for v in np.exp(best))
    if beta <= 0:
        return {"ok": False}
    eta = np.array([[a_bb / beta, a_bs / beta], [a_sb / beta, a_ss / beta]])
    try:
        radius = float(max(abs(np.linalg.eigvals(eta))))
    except np.linalg.LinAlgError:
        radius = float("nan")
    return {"ok": True, "eta_bb": eta[0, 0], "eta_bs": eta[0, 1], "eta_sb": eta[1, 0], "eta_ss": eta[1, 1],
            "spectral_radius": radius, "beta": beta, "n_buy": n_b, "n_sell": n_s,
            "stationary": bool(radius < 1.0)}
