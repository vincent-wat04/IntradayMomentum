"""Univariate / bivariate Hawkes process: MLE fit, branching ratio, time-rescaling goodness of fit.

Scope: deliberately minimal (no external point-process library — this project's convention is to
reimplement small numerical cores so every step is auditable, matching the poisoning-test ethos in
studies/audit/harness.py). Two kernels are supported:

  exponential:  phi(s) = alpha * beta * exp(-beta * s)           (branching ratio n = alpha)
  power law:    phi(s) = (theta * k / c) * (1 + s/c)^(-1-theta)  (Omori-type decay, n = k)

Both are parametrized so that the branching ratio is a direct parameter (not alpha/beta), which
keeps the optimizer numerically stable and makes "n >= 1" (explosive / non-stationary) easy to flag.

Multivariate exponential model shares one decay rate beta_j per *source* process j (not one beta
per (i, j) pair) — this is the standard simplification used when the event count is too small to
identify a full D^2-parameter decay matrix; see docs/PROPOSAL_hawkes_crash.md S3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

MAX_LOOKBACK = 2000  # 幂律核只累加最近 MAX_LOOKBACK 个事件的贡献,见 fit_powerlaw_hawkes 附近的说明


# ──────────────────────────────────────────────────────────────────────────
# Univariate exponential kernel
# ──────────────────────────────────────────────────────────────────────────

def _exp_loglik(params, t, T):
    """params = (mu, n, beta) with n = branching ratio = alpha/beta; alpha = n*beta."""
    mu, n, beta = params
    if mu <= 0 or n <= 0 or beta <= 0:
        return 1e12
    m = len(t)
    if m == 0:
        return mu * T
    alpha = n * beta
    A = np.empty(m)  # A[i] = sum_{j<i} exp(-beta*(t_i - t_j))
    A[0] = 0.0
    for i in range(1, m):
        A[i] = np.exp(-beta * (t[i] - t[i - 1])) * (A[i - 1] + 1.0)
    lam = mu + alpha * A
    if np.any(lam <= 0):
        return 1e12
    ll = np.sum(np.log(lam)) - mu * T - (alpha / beta) * np.sum(1.0 - np.exp(-beta * (T - t)))
    return -ll


@dataclass
class ExpHawkesFit:
    mu: float
    n: float       # branching ratio
    beta: float
    loglik: float
    converged: bool

    @property
    def alpha(self) -> float:
        return self.n * self.beta

    def compensator(self, t: np.ndarray, T: float) -> np.ndarray:
        """Lambda(t_i) - Lambda(t_{i-1}) for i=1..m (consecutive compensator increments),
        used by the time-rescaling GOF test. T is unused here (kept for a uniform signature
        with PowerLawHawkesFit.compensator) since the exponential kernel's increments only
        depend on the running state up to t_i, not on the upper bound T."""
        m = len(t)
        A = np.empty(m)
        A[0] = 0.0
        for i in range(1, m):
            A[i] = np.exp(-self.beta * (t[i] - t[i - 1])) * (A[i - 1] + 1.0)
        # Lambda(t_i) - Lambda(t_{i-1}) = mu*(t_i-t_{i-1}) + (alpha/beta)*[A[i-1]*(1-decay) + decay_each...]
        # Simplest correct form: integrate the intensity directly between consecutive points.
        out = np.empty(m)
        prev_t = 0.0
        prev_A = 0.0
        for i in range(m):
            dt = t[i] - prev_t
            decay = np.exp(-self.beta * dt)
            integral = self.mu * dt + (self.alpha / self.beta) * prev_A * (1.0 - decay)
            out[i] = integral
            prev_A = prev_A * decay + 1.0
            prev_t = t[i]
        return out


def fit_exp_hawkes(t: np.ndarray, T: float, n0: float = 0.3, beta0: float = 1.0) -> ExpHawkesFit:
    """t: sorted event times in [0, T] (seconds or any consistent unit). Returns the MLE fit."""
    t = np.asarray(t, dtype=float)
    mu0 = max(len(t) / T * (1 - n0), 1e-6)
    x0 = np.log([mu0, n0, beta0])

    def obj(x):
        mu, n, beta = np.exp(x)
        return _exp_loglik((mu, n, beta), t, T)

    res = optimize.minimize(obj, x0, method="Nelder-Mead",
                             options=dict(maxiter=4000, xatol=1e-7, fatol=1e-7))
    mu, n, beta = np.exp(res.x)
    return ExpHawkesFit(mu=mu, n=n, beta=beta, loglik=-res.fun, converged=bool(res.success))


# ──────────────────────────────────────────────────────────────────────────
# Univariate power-law (Omori) kernel — O(m^2), fine for the event counts in this study
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class PowerLawHawkesFit:
    mu: float
    n: float        # branching ratio = k  (kernel integrates to k over [0, inf))
    c: float
    theta: float
    loglik: float
    converged: bool

    def _kernel(self, s):
        return (self.theta * self.n / self.c) * (1.0 + s / self.c) ** (-1.0 - self.theta)

    def _kernel_integral(self, s):
        """Integral of the kernel from 0 to s (s may be an array)."""
        return self.n * (1.0 - (1.0 + s / self.c) ** (-self.theta))

    def compensator(self, t: np.ndarray, T: float, max_lookback: int = MAX_LOOKBACK) -> np.ndarray:
        m = len(t)
        out = np.empty(m)
        for i in range(m):
            lo = 0.0 if i == 0 else t[i - 1]
            hi = t[i]
            base = self.mu * (hi - lo)
            # sum over the most recent max_lookback events strictly before lo (see MAX_LOOKBACK note)
            j0 = max(0, i - max_lookback)
            tj = t[j0:i]
            tail = float(np.sum(self._kernel_integral(hi - tj) - self._kernel_integral(lo - tj)))
            out[i] = base + tail
        return out


def _powerlaw_loglik(params, t, T, max_lookback: int = MAX_LOOKBACK):
    """O(m*max_lookback) 而非 O(m^2):只累加每个事件之前最近 max_lookback 个事件的核贡献。
    幂律核衰减慢(长记忆),严格意义上截断会漏掉早期事件的微小尾部贡献;但给定典型 theta>=0.3,
    2000 个事件之外的贡献在数值上可忽略,而 m 可能上万,O(m^2) 在 Nelder-Mead 的几百次函数求值下
    不可行。这是计算近似,不是统计假设的放松——见 docs/PROPOSAL_hawkes_crash.md 偏差记录。"""
    mu, n, c, theta = params
    if mu <= 0 or n <= 0 or c <= 0 or theta <= 0 or n >= 50:
        return 1e12
    m = len(t)
    if m == 0:
        return mu * T
    lam = np.empty(m)
    for i in range(m):
        if i == 0:
            lam[i] = mu
        else:
            lo = max(0, i - max_lookback)
            s = t[i] - t[lo:i]
            lam[i] = mu + np.sum((theta * n / c) * (1.0 + s / c) ** (-1.0 - theta))
    if np.any(lam <= 0):
        return 1e12
    tail_T = np.sum(n * (1.0 - (1.0 + (T - t) / c) ** (-theta)))
    ll = np.sum(np.log(lam)) - mu * T - tail_T
    return -ll


def fit_powerlaw_hawkes(t: np.ndarray, T: float, n0: float = 0.5, c0: float = 1.0,
                         theta0: float = 1.0) -> PowerLawHawkesFit:
    t = np.asarray(t, dtype=float)
    mu0 = max(len(t) / T * (1 - min(n0, 0.9)), 1e-6)
    x0 = np.log([mu0, n0, c0, theta0])

    def obj(x):
        mu, n, c, theta = np.exp(x)
        return _powerlaw_loglik((mu, n, c, theta), t, T)

    res = optimize.minimize(obj, x0, method="Nelder-Mead",
                             options=dict(maxiter=6000, xatol=1e-7, fatol=1e-7))
    mu, n, c, theta = np.exp(res.x)
    return PowerLawHawkesFit(mu=mu, n=n, c=c, theta=theta, loglik=-res.fun, converged=bool(res.success))


# ──────────────────────────────────────────────────────────────────────────
# Bivariate exponential kernel, one decay rate per *source* process
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class BivarExpHawkesFit:
    mu: np.ndarray        # (2,)
    n: np.ndarray         # (2,2) branching ratio n[i,j] = contribution of source j to target i
    beta: np.ndarray      # (2,)  decay rate per source
    loglik: float
    converged: bool
    loglik_indep: float   # sum of the two independent univariate fits' loglik, for the LR test

    def lr_test_cross_excitation(self) -> dict:
        """Likelihood-ratio test: full bivariate model vs. two independent univariate models.
        2 extra free parameters (n[0,1], n[1,0]) under H0: both are 0."""
        lr = 2.0 * (self.loglik - self.loglik_indep)
        p = 1.0 - stats.chi2.cdf(max(lr, 0.0), df=2)
        return dict(lr_stat=lr, p_value=p)


def fit_bivar_exp_hawkes(events: list[tuple[np.ndarray, int]], T: float) -> BivarExpHawkesFit:
    """events: list of (time, type) pairs is NOT the input; instead pass t0, t1 arrays directly
    via fit_bivar_exp_hawkes_from_arrays. Kept as a thin dispatcher for readability at call sites."""
    raise NotImplementedError("use fit_bivar_exp_hawkes_from_arrays")


def fit_bivar_exp_hawkes_from_arrays(t0: np.ndarray, t1: np.ndarray, T: float) -> BivarExpHawkesFit:
    t0 = np.asarray(t0, dtype=float); t1 = np.asarray(t1, dtype=float)
    merged_t = np.concatenate([t0, t1])
    merged_type = np.concatenate([np.zeros(len(t0), dtype=int), np.ones(len(t1), dtype=int)])
    order = np.argsort(merged_t)
    merged_t = merged_t[order]; merged_type = merged_type[order]

    def neg_loglik(x):
        mu = np.exp(x[0:2])
        n = np.exp(x[2:6]).reshape(2, 2)       # n[i,j]
        beta = np.exp(x[6:8])                   # per source j
        if np.any(n > 50):
            return 1e12
        m = len(merged_t)
        A = np.zeros((2, 2))                     # A[i,j] running sum for target i from source j
        lam_log_sum = 0.0
        prev_t = 0.0
        for k in range(m):
            dt = merged_t[k] - prev_t
            decay = np.exp(-beta * dt)            # (2,)
            A = A * decay[None, :]                # decay all running sums by elapsed time
            tgt = merged_type[k]
            lam = mu[tgt] + np.sum(n[tgt, :] * beta * A[tgt, :])
            if lam <= 0:
                return 1e12
            lam_log_sum += np.log(lam)
            src = merged_type[k]
            A[:, src] += 1.0
            prev_t = merged_t[k]
        tail_T = 0.0
        for j, tj in enumerate([t0, t1]):
            for i in range(2):
                tail_T += n[i, j] * np.sum(1.0 - np.exp(-beta[j] * (T - tj)))
        ll = lam_log_sum - mu.sum() * T - tail_T
        return -ll

    x0 = np.log(np.concatenate([
        [len(t0) / T * 0.7, len(t1) / T * 0.7],
        [0.2, 0.05, 0.05, 0.2],
        [1.0, 1.0],
    ]))
    res = optimize.minimize(neg_loglik, x0, method="Nelder-Mead",
                             options=dict(maxiter=8000, xatol=1e-6, fatol=1e-6))
    mu = np.exp(res.x[0:2]); n = np.exp(res.x[2:6]).reshape(2, 2); beta = np.exp(res.x[6:8])

    fit0 = fit_exp_hawkes(t0, T)
    fit1 = fit_exp_hawkes(t1, T)
    return BivarExpHawkesFit(mu=mu, n=n, beta=beta, loglik=-res.fun, converged=bool(res.success),
                              loglik_indep=fit0.loglik + fit1.loglik)


# ──────────────────────────────────────────────────────────────────────────
# Goodness of fit: time-rescaling theorem
# ──────────────────────────────────────────────────────────────────────────

def time_rescaling_test(compensator_increments: np.ndarray) -> dict:
    """If the model is correct, successive compensator increments (Lambda(t_i)-Lambda(t_{i-1}))
    are iid Exp(1). KS test against Exp(1) checks the marginal; Ljung-Box on the increments
    checks for residual autocorrelation (a model with the right marginal but wrong clustering
    structure can still fail this)."""
    x = np.asarray(compensator_increments, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    ks = stats.kstest(x, "expon")
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(x, lags=[10], return_df=True)
    return dict(ks_stat=ks.statistic, ks_p=ks.pvalue,
                lb_stat=float(lb["lb_stat"].iloc[0]), lb_p=float(lb["lb_pvalue"].iloc[0]),
                n=len(x), mean=float(np.mean(x)))
