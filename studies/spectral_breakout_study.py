"""Pre-registered v2 multi-scale spectral features on canonical phase-0 v5 events.

This study first builds a common feature-ready population. It then evaluates fixed
M0--M8 ridge/logistic ablations with purged expanding annual predictions. M9/wavelets
are deliberately absent until a prior mechanism gate passes.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pandas.tseries.offsets import BDay
from sklearn.linear_model import LogisticRegression, Ridge

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(HERE / "audit"), str(REPO)]

from etft.intraday.bars import load_bars
from quantkit.stats.spectral_breakout import (
    PROFILE_DAYS, WINDOW_MINUTES, causal_mpf_cumulative, fourier_lowpass_profile,
    multi_scale_features, signed_volume_proxies,
)

TAB = REPO / "outputs" / "tables"
ALPHAS = (0.1, 1.0, 10.0)
EMBARGO_DAYS = 21
BOOT_BLOCK = 10
BOOT_REPS = 1_000


def _event_indices(b, event):
    columns = list(b.c.columns)
    day = pd.Timestamp(event.trading_date)
    day_index = int(np.where(b.days == day)[0][0])
    decision = pd.Timestamp(event.check_timestamp).strftime("%H:%M")
    entry = pd.Timestamp(event.entry_timestamp).strftime("%H:%M")
    return day_index, columns.index(decision), columns.index(entry)


def _labels(b, event, day_index, entry_index):
    side, entry = int(event.direction), float(event.entry_price)
    last = int(b.last_idx.iloc[day_index])
    values = {}
    for minutes, name in ((1, "r1m"), (5, "r5m"), (30, "r30m")):
        end = entry_index + minutes
        if end > last or not np.isfinite(b.o.iloc[day_index, end]):
            values[name] = np.nan
            continue
        values[name] = side * np.log(float(b.o.iloc[day_index, end]) / entry)
    horizon = entry_index + 30
    if horizon > last:
        values["mfe30"] = np.nan
        values["mae30"] = np.nan
    else:
        high = b.h.iloc[day_index, entry_index:horizon].to_numpy(float)
        low = b.l.iloc[day_index, entry_index:horizon].to_numpy(float)
        if side > 0:
            values["mfe30"] = float(np.nanmax(high / entry - 1.0))
            values["mae30"] = float(np.nanmin(low / entry - 1.0))
        else:
            values["mfe30"] = float(np.nanmax(1.0 - low / entry))
            values["mae30"] = float(np.nanmin(1.0 - high / entry))
    values["positive_r30"] = float(values["r30m"] > 0) if np.isfinite(values["r30m"]) else np.nan
    return values


def build_feature_table(events, b):
    """Construct all v2 features with a shared 120-minute, 20-day causal gate."""
    rows = []
    full_history = np.asarray(b.last_idx >= 389)
    for event in events.itertuples(index=False):
        day_index, decision_index, entry_index = _event_indices(b, event)
        cutoff = decision_index - 1  # strict feature time: bar before decision bar
        prior = np.flatnonzero(full_history[:day_index])
        base = dict(event_id=event.event_id, trading_date=pd.Timestamp(event.trading_date),
                    check_timestamp=pd.Timestamp(event.check_timestamp), entry_timestamp=pd.Timestamp(event.entry_timestamp),
                    direction=int(event.direction), decision_index=decision_index, feature_cutoff_index=cutoff,
                    feature_ready=False, actual_signal_pnl=float(event.actual_signal_pnl),
                    actual_signal_return=float(event.actual_signal_return), s3=float(event.s3),
                    breakout_distance=float(event.breakout_distance), sigma_clock=float(event.sigma_clock),
                    rvol=float(event.rvol), rv_ratio=float(event.rv_ratio),
                    ffa_keep=float(event.ffa_keep), is_fomc=float(event.is_fomc),
                    v5_branch=str(event.v5_branch), check_clock=pd.Timestamp(event.check_timestamp).strftime("%H:%M"))
        labels = _labels(b, event, day_index, entry_index)
        if cutoff + 1 < WINDOW_MINUTES or len(prior) < PROFILE_DAYS:
            rows.append({**base, **labels, "feature_status": "insufficient_causal_history"})
            continue
        start = cutoff - WINDOW_MINUTES + 1
        previous_close = np.r_[
            float(b.c.iloc[day_index, start - 1]) if start > 0 else float(b.day_open.iloc[day_index]),
            b.c.iloc[day_index, start:cutoff].to_numpy(float),
        ]
        window = slice(start, cutoff + 1)
        history = b.v.iloc[prior[-PROFILE_DAYS:], :].to_numpy(float)
        features = multi_scale_features(
            b.o.iloc[day_index, window].to_numpy(float), b.h.iloc[day_index, window].to_numpy(float),
            b.l.iloc[day_index, window].to_numpy(float), b.c.iloc[day_index, window].to_numpy(float),
            b.v.iloc[day_index, window].to_numpy(float), int(event.direction), history,
            previous_close=previous_close,
        )
        for proxy in ("sv_oc", "sv_cc", "sv_clv"):
            features[f"{proxy}_entropy_x_da"] = (
                features[f"{proxy}_sign_entropy_mean"] * features[f"{proxy}_directional_agreement_weighted"]
            )
        rows.append({**base, **labels, **features, "feature_ready": True, "feature_status": "ready"})
    return pd.DataFrame(rows).sort_values(["trading_date", "entry_timestamp", "event_id"]).reset_index(drop=True)


def _design(frame, columns, medians=None, means=None, scales=None):
    x = frame[columns].replace([np.inf, -np.inf], np.nan).astype(float)
    if medians is None:
        medians = x.median().fillna(0.0)
    x = x.fillna(medians)
    if means is None:
        means = x.mean()
    if scales is None:
        scales = x.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    return ((x - means) / scales).to_numpy(float), medians, means, scales


def _base_columns(frame):
    clocks = pd.get_dummies(frame.check_clock, prefix="clock", dtype=float)
    names = []
    out = frame[["s3", "breakout_distance", "sigma_clock", "ffa_keep", "is_fomc"]].copy()
    out = pd.concat([out, clocks], axis=1)
    for column in out.columns:
        frame[f"_m0_{column}"] = out[column].to_numpy()
        names.append(f"_m0_{column}")
    return names


def model_columns(frame):
    m0 = _base_columns(frame)
    activity = [column for column in frame if column.startswith("mean_profile_") or column.startswith("daily_power_")]
    proxy_prefixes = ("sv_oc_", "sv_cc_", "sv_clv_")
    signed_suffixes = ("_net_flow", "_gross_flow", "_energy", "_signed_flow_ratio")
    signed = [column for column in frame if column.startswith(proxy_prefixes) and column.endswith(signed_suffixes)] + ["clv_zero_range_count"]
    agreement = [column for column in frame if column.startswith(proxy_prefixes) and column.endswith(("_directional_agreement", "_directional_agreement_weighted"))]
    entropy = [column for column in frame if column.startswith(proxy_prefixes) and column.endswith(("_sign_entropy", "_sign_entropy_mean", "_entropy_x_da"))]
    persistence = [column for column in frame if column.startswith(proxy_prefixes) and column.endswith(("_directional_persistence", "_sign_autocorr"))]
    vwap = [column for column in frame if column.startswith("vwap")]
    impact = [column for column in frame if column in {"volume_weighted_momentum", "price_impact_proxy", "absorption_proxy"} or column.endswith(("volume_return_coherence", "cross_phase_lag"))]
    groups = {
        "M0": m0,
        "M1": m0 + ["rvol"],
        "M2": m0 + ["rvol"] + activity,
        "M3": m0 + ["rvol"] + activity + signed,
        "M4": m0 + ["rvol"] + activity + signed + agreement,
        "M5": m0 + ["rvol"] + activity + signed + agreement + entropy,
        "M6": m0 + ["rvol"] + activity + signed + agreement + entropy + persistence,
        "M7": m0 + ["rvol"] + activity + signed + agreement + entropy + persistence + vwap,
        "M8": m0 + ["rvol"] + activity + signed + agreement + entropy + persistence + vwap + impact,
    }
    for name, columns in groups.items():
        if len(columns) != len(set(columns)):
            raise AssertionError(f"{name} has duplicate feature columns")
    return groups


def _purged_train(frame, before):
    return frame[frame.trading_date < pd.Timestamp(before) - BDay(EMBARGO_DAYS)].copy()


def _select_alpha(train, columns, target):
    years = sorted(train.trading_date.dt.year.unique())
    errors = {alpha: [] for alpha in ALPHAS}
    for year in years[2:]:
        validation = train[train.trading_date.dt.year == year]
        fit = _purged_train(train, pd.Timestamp(f"{year}-01-01"))
        if len(fit) < 40 or len(validation) < 10:
            continue
        xfit, med, mean, scale = _design(fit, columns)
        xval, _, _, _ = _design(validation, columns, med, mean, scale)
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha).fit(xfit, fit[target].to_numpy(float))
            errors[alpha].append(np.mean((validation[target].to_numpy(float) - model.predict(xval)) ** 2))
    usable = {alpha: np.mean(value) for alpha, value in errors.items() if value}
    return min(usable, key=usable.get) if usable else 1.0


def oof_models(frame, groups, target="r30m"):
    """Purged expanding-year OOF return and positive-r30 probability predictions."""
    rows = []
    years = sorted(frame.trading_date.dt.year.unique())
    for name, columns in groups.items():
        for year in years:
            test = frame[frame.trading_date.dt.year == year]
            train = _purged_train(frame, pd.Timestamp(f"{year}-01-01"))
            if len(train) < 60 or len(test) < 10:
                continue
            alpha = _select_alpha(train, columns, target)
            xtrain, med, mean, scale = _design(train, columns)
            xtest, _, _, _ = _design(test, columns, med, mean, scale)
            ridge = Ridge(alpha=alpha).fit(xtrain, train[target].to_numpy(float))
            classes = (train[target].to_numpy(float) > 0).astype(int)
            if len(np.unique(classes)) == 2:
                logistic = LogisticRegression(C=1.0 / alpha, max_iter=2_000).fit(xtrain, classes)
                probability = logistic.predict_proba(xtest)[:, 1]
            else:
                probability = np.full(len(test), np.nan)
            rows.append(pd.DataFrame({
                "event_id": test.event_id.to_numpy(), "model": name, "target": target, "test_year": year,
                "train_end_exclusive": pd.Timestamp(f"{year}-01-01") - BDay(EMBARGO_DAYS),
                "alpha": alpha, "prediction": ridge.predict(xtest),
                "probability": probability,
            }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def sharpe(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(252)) if len(x) > 1 and x.std(ddof=1) > 0 else np.nan


def _block_bootstrap_sr(values, reps=BOOT_REPS):
    values = np.asarray(values, float)
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(0)
    draws = []
    blocks = int(np.ceil(len(values) / BOOT_BLOCK))
    for _ in range(reps):
        starts = rng.integers(0, max(len(values) - BOOT_BLOCK + 1, 1), blocks)
        index = np.clip((starts[:, None] + np.arange(BOOT_BLOCK)).ravel()[:len(values)], 0, len(values) - 1)
        draws.append(sharpe(values[index]))
    return tuple(np.percentile(draws, [2.5, 97.5]))


def max_t_daily_permutation(frame, predictions, target, reps=BOOT_REPS):
    """Return raw daily score p and exploratory max-|t| block-permutation p."""
    target_series = frame.groupby("trading_date")[target].mean().sort_index()
    daily = predictions.merge(frame[["event_id", "trading_date"]], on="event_id", how="inner")
    score = daily.pivot_table(index="trading_date", columns="model", values="prediction", aggfunc="mean").reindex(target_series.index)
    usable = target_series.notna() & score.notna().all(axis=1)
    y, x = target_series[usable].to_numpy(float), score.loc[usable]
    if len(y) < 20:
        return {}
    fits = {name: sm.OLS(y, sm.add_constant(x[name])).fit() for name in x}
    observed = {name: float(fit.tvalues.iloc[1]) for name, fit in fits.items()}
    raw_p = {name: float(fit.pvalues.iloc[1]) for name, fit in fits.items()}
    rng = np.random.default_rng(0)
    block_count = int(np.ceil(len(y) / BOOT_BLOCK))
    null_max = []
    starts = np.arange(0, len(y), BOOT_BLOCK)
    blocks = [np.arange(start, min(start + BOOT_BLOCK, len(y))) for start in starts]
    for _ in range(reps):
        order = rng.permutation(len(blocks))
        index = np.concatenate([blocks[item] for item in order])[:len(y)]
        y_null = y[index]
        null_max.append(max(abs(sm.OLS(y_null, sm.add_constant(x[name])).fit().tvalues.iloc[1]) for name in x))
    null_max = np.asarray(null_max)
    return {name: {"raw_p": raw_p[name], "max_t_p": float((null_max >= abs(value)).mean())}
            for name, value in observed.items()}


def model_metrics(frame, predictions, target="r30m"):
    rows = []
    rw = max_t_daily_permutation(frame, predictions, target)
    for name, pred in predictions.groupby("model"):
        data = frame.merge(pred, on="event_id", how="inner", validate="one_to_many")
        if data.empty:
            continue
        quantile = pd.qcut(data.prediction.rank(method="first"), 5, labels=False)
        qmean = data.groupby(quantile)[target].mean()
        mono = np.mean(np.diff(qmean.to_numpy()) >= 0) if len(qmean) == 5 else np.nan
        top = data[quantile == quantile.max()]
        daily_all = data.groupby("trading_date")[target].mean()
        daily_top = top.groupby("trading_date")[target].mean().reindex(daily_all.index).fillna(0.0)
        incremental = daily_top - daily_all
        sr_low, sr_high = _block_bootstrap_sr(incremental.to_numpy(float))
        hac = sm.OLS(data[target], sm.add_constant(data.prediction)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        cluster = sm.OLS(data[target], sm.add_constant(data.prediction)).fit(cov_type="cluster", cov_kwds={"groups": data.trading_date})
        early = data[data.trading_date.dt.year == 2022]
        test = data[data.trading_date.dt.year >= 2023]
        def slope(part):
            return np.nan if len(part) < 20 else float(sm.OLS(part[target], sm.add_constant(part.prediction)).fit().params.iloc[1])
        rows.append(dict(
            model=name, target=target, events=len(data), days=data.trading_date.nunique(), hac_t=hac.tvalues.iloc[1],
            daily_model_score_p=rw.get(name, {}).get("raw_p", np.nan),
            exploratory_max_t_daily_p=rw.get(name, {}).get("max_t_p", np.nan),
            day_cluster_t=cluster.tvalues.iloc[1], coefficient=hac.params.iloc[1],
            early_2022_oof_coefficient=slope(early), test_oof_coefficient=slope(test),
            quintile_q1=qmean.iloc[0] if len(qmean) else np.nan, quintile_q5=qmean.iloc[-1] if len(qmean) else np.nan,
            monoscore=mono, brier=np.mean((data.probability - (data[target] > 0).astype(float)) ** 2),
            calibration_gap=data.probability.mean() - (data[target] > 0).mean(),
            incremental_return=incremental.mean(), incremental_sharpe=sharpe(incremental),
            incremental_sharpe_lo=sr_low, incremental_sharpe_hi=sr_high,
            legacy_actual_pnl_attribution=top.actual_signal_pnl.sum() - data.actual_signal_pnl.sum() / 5.0,
            actual_pnl_per_event_delta=top.actual_signal_pnl.mean() - data.actual_signal_pnl.mean(),
        ))
    result = pd.DataFrame(rows)
    # Holm is the confirmed family-wise correction for M1--M8 model-score tests.
    if len(result):
        from statsmodels.stats.multitest import multipletests
        for group_target, index in result.groupby("target").groups.items():
            selected = result.loc[index].query("model != 'M0'").index
            if len(selected):
                p = result.loc[selected, "daily_model_score_p"].fillna(1.0).to_numpy()
                result.loc[selected, "holm_model_score_p"] = multipletests(p, method="holm")[1]
    return result


def feature_summary(frame):
    numeric = frame.select_dtypes(include="number")
    rows = []
    for column in numeric:
        if column in {"phase", "direction", "feature_ready"}:
            continue
        rows.append(dict(feature=column, n=numeric[column].notna().sum(), mean=numeric[column].mean(),
                         std=numeric[column].std(), missing=numeric[column].isna().mean()))
    return pd.DataFrame(rows)


def mpf_entry_multiplier(b, baseline_s3):
    """H1: replace only the expected cumulative-volume denominator in s3."""
    import ivol_entry_study as IE
    volume = np.nan_to_num(b.v.to_numpy(float), nan=0.0)
    full = np.asarray(b.last_idx >= 389)
    expected = np.full_like(volume, np.nan)
    for day in range(len(volume)):
        prior = np.flatnonzero(full[:day])
        if len(prior) >= PROFILE_DAYS:
            expected[day] = np.cumsum(fourier_lowpass_profile(volume[prior[-PROFILE_DAYS:]]))
    close = b.c.ffill(axis=1).to_numpy(float)
    activity = IE.day_arrays(close, b.day_open.to_numpy(float))
    cumulative = np.cumsum(volume, axis=1)
    base = baseline_s3.to_numpy(float).copy()
    valid = np.isfinite(expected) & (expected > 0) & np.isfinite(activity["S_rv"]) & (activity["S_rv"] > 0)
    candidate = np.full_like(base, np.nan)
    candidate[valid] = np.clip(np.sqrt((activity["cRV"][valid] / activity["S_rv"][valid]) /
                                       (cumulative[valid] / expected[valid])), 1.0, 2.0)
    base[valid] = candidate[valid]
    return pd.DataFrame(base, index=b.days, columns=b.c.columns), expected


def directional_entry_simulator():
    """State-machine preserving directional entry multipliers; stop bands stay unchanged."""
    from audit import reimpl_noise as RI
    source = inspect.getsource(RI.simulate)
    replacements = [
        ("sides=\"both\", skip_dows=(), skip_days=None):",
         "sides=\"both\", skip_dows=(), skip_days=None, entry_mult_long=None, entry_mult_short=None):"),
        ("        lb = lo_ref.loc[d] * (1 - vm_s * s_row)      # 下轨用空头的 vm\n",
         "        lb = lo_ref.loc[d] * (1 - vm_s * s_row)      # 下轨用空头的 vm\n"
         "        _ml = 1.0 if entry_mult_long is None else entry_mult_long.loc[d].to_numpy()\n"
         "        _ms = 1.0 if entry_mult_short is None else entry_mult_short.loc[d].to_numpy()\n"
         "        ub_e = hi_ref.loc[d] * (1 + vm_l * s_row * _ml)\n"
         "        lb_e = lo_ref.loc[d] * (1 - vm_s * s_row * _ms)\n"),
        ("            if shares == 0 and not need_rearm and k >= no_entry_before and side_now != 0:\n",
         "            side_e = 1 if px_now > ub_e[k] else (-1 if px_now < lb_e[k] else 0)\n"
         "            if (sides == \"long\" and side_e < 0) or (sides == \"short\" and side_e > 0):\n"
         "                side_e = 0\n"
         "            if shares == 0 and not need_rearm and k >= no_entry_before and side_e != 0:\n"),
    ]
    for old, new in replacements:
        assert source.count(old) == 1, f"directional simulator anchor missing: {old[:40]}"
        source = source.replace(old, new)
    start = source.index("if shares == 0 and not need_rearm and k >= no_entry_before and side_e != 0:")
    end = source.index("# ---- 收盘 MOC 平仓")
    block = source[start:end].replace("side_now", "side_e")
    source = source[:start] + block + source[end:]
    source = source.replace("def simulate(", "def simulate_directional_entry(", 1)
    namespace = dict(RI.__dict__)
    exec(compile(source, "<simulate_directional_entry>", "exec"), namespace)
    return namespace["simulate_directional_entry"]


def signed_directional_multipliers(b, baseline_s3, proxy_name):
    """H2: frozen direction-aware s3 candidates from strictly pre-decision SV proxies."""
    open_ = b.o.to_numpy(float); high = b.h.to_numpy(float); low = b.l.to_numpy(float)
    close = b.c.to_numpy(float); volume = np.nan_to_num(b.v.to_numpy(float), nan=0.0)
    base = baseline_s3.to_numpy(float)
    long = base.copy(); short = base.copy()
    for day in range(len(b.days)):
        proxy = signed_volume_proxies(open_[day], high[day], low[day], close[day], volume[day])[proxy_name]
        for decision in range(WINDOW_MINUTES, len(proxy)):
            flow = proxy[decision - WINDOW_MINUTES:decision]
            ratio = flow.sum() / max(np.abs(flow).sum(), 1e-12)
            long[day, decision] = np.clip(base[day, decision] * np.exp(-0.5 * ratio), 1.0, 2.0)
            short[day, decision] = np.clip(base[day, decision] * np.exp(+0.5 * ratio), 1.0, 2.0)
    return (pd.DataFrame(long, index=b.days, columns=b.c.columns),
            pd.DataFrame(short, index=b.days, columns=b.c.columns))


def _phase0_paths(b, inputs, normal_multiplier, fomc_multiplier, directional=False):
    """Actual normal/FOMC phase-0 paths, without changing schedule or state machine."""
    import liquidity_inverse_study as LI
    import sleeve_anatomy as SA
    from event_calendar import FOMC_DECISION
    skipped = set(b.days[inputs["keep"].to_numpy() == 0])
    fomc = set(pd.DatetimeIndex(FOMC_DECISION).intersection(b.days))
    nonfomc = set(b.days).difference(fomc)
    if directional:
        simulator = directional_entry_simulator()
        normal = simulator(b, checks=SA.chk(0), sizing="voltarget", max_lev=4.0, reentry="hold",
                           half_spread=LI.HS0, commission=LI.CM0, skip_days=skipped,
                           entry_mult_long=normal_multiplier[0], entry_mult_short=normal_multiplier[1], **SA.BASE)
        late = simulator(b, checks=[clock for clock in SA.chk(0) if clock >= "14:30"], sizing="voltarget", max_lev=4.0,
                         reentry="hold", half_spread=0.005, commission=0.0045, skip_days=skipped.union(nonfomc),
                         entry_mult_long=fomc_multiplier[0], entry_mult_short=fomc_multiplier[1], **SA.BASE)
    else:
        import r3_study as R3
        normal = R3.SIM_E(b, checks=SA.chk(0), sizing="voltarget", max_lev=4.0, reentry="hold",
                          half_spread=LI.HS0, commission=LI.CM0, skip_days=skipped,
                          entry_mult=normal_multiplier, **SA.BASE)
        late = R3.SIM_E(b, checks=[clock for clock in SA.chk(0) if clock >= "14:30"], sizing="voltarget", max_lev=4.0,
                        reentry="hold", half_spread=0.005, commission=0.0045, skip_days=skipped.union(nonfomc),
                        entry_mult=fomc_multiplier, **SA.BASE)
    return {0: normal}, {0: late}


def _portfolio_from_phase0(environment, paths_normal, paths_fomc):
    """Corrected/PIT phase-0 v5 assembly holding the incumbent PPP fit fixed."""
    import review_checks as RC
    import pr2_accounting_check as AC
    import liquidity_inverse_study as LI
    import noise_core_dd as NC
    import r3_study as R3
    import unified_sizing_posthoc as P
    import v5_phase_rank_study as VPR
    from event_calendar import FOMC_DECISION
    from quantkit.backtest.portfolio import build_v5
    import round3_common as C

    days, info, ordinary, bars = (environment[key] for key in ("days", "I", "om", "b"))
    scale = (bars.day_close / LI.tqqq_traded_px(days)) / 3.0
    # This exactly follows v5_phase_rank_study: a common baseline PPP fit and
    # corrected phase-specific legs including 15:40 active-exit and exit costs.
    fomc = pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)), index=days)
    average = R3.legs_k(environment["PHb"], environment["PHf"], bars, environment["keep"])
    exit_lb, exit_sb = AC.exit_cost(environment["PHb"], days)
    exit_lf, exit_sf = AC.exit_cost(environment["PHf"], days)
    average["L2"] -= exit_lb.where(~fomc, exit_lf) * environment["keep"]
    average["S2"] -= exit_sb.where(~fomc, exit_sf) * environment["keep"]
    sizing = R3.sizing(environment["X"], P.CLEAN + ["dur_rate"], average, info,
                       environment["sel"], days, "mv", "lin")
    kl = sizing.kl.where(ordinary, 1.0).fillna(1.0)
    ks = sizing.ks.where(ordinary, 1.0).fillna(1.0)
    candidate_environment = {**environment, "PHb": paths_normal, "PHf": paths_fomc}
    legs = VPR.phase_legs(candidate_environment, 0, scale)
    sleeve = kl * legs["L2"] + ks * legs["S2"] + info["ov"] - (
        kl * legs["GL"] + ks * legs["GS"]
    ) * legs["keep"]
    weights = NC.core_weights(C.load_close("yahoo/QQQ.parquet"))[0]["base"].reindex(info["bh"].index).ffill().fillna(1.0).reindex(days).fillna(1.0).to_numpy()
    multiplier = np.maximum(kl, ks).to_numpy()
    port_base = info["leg1"] + sleeve
    portfolio = build_v5(weights, sleeve.to_numpy(), info["e_vt"].fillna(0).to_numpy(), multiplier,
                         info["bh"].to_numpy(), port_base.to_numpy(), rho=1.5, pit_cap=True)
    return portfolio["port"]


def _sr(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * np.sqrt(252)


def _bootstrap_sr_delta(candidate, baseline, mask, reps=2_000):
    x, y = np.asarray(candidate)[mask], np.asarray(baseline)[mask]
    rng = np.random.default_rng(0); count = len(x); blocks = int(np.ceil(count / BOOT_BLOCK)); draws = []
    for _ in range(reps):
        starts = rng.integers(0, max(count - BOOT_BLOCK + 1, 1), blocks)
        index = np.clip((starts[:, None] + np.arange(BOOT_BLOCK)).ravel()[:count], 0, count - 1)
        draws.append(_sr(x[index]) - _sr(y[index]))
    draws = np.asarray(draws)
    return _sr(x) - _sr(y), *np.percentile(draws, [2.5, 97.5]), draws


def _entry_audit(candidate, normal, late):
    from event_calendar import FOMC_DECISION
    fomc = set(pd.DatetimeIndex(FOMC_DECISION))
    rows = []
    for branch, paths in (("normal", normal), ("fomc_late", late)):
        fills = paths[0][1]
        if not len(fills):
            continue
        entry = fills[fills.kind.astype(str).str.startswith("ENTRY")].copy()
        if not len(entry):
            continue
        entry["day"] = pd.to_datetime(entry.day)
        entry = entry[~entry.day.isin(fomc)] if branch == "normal" else entry[entry.day.isin(fomc)]
        if entry.empty:
            continue
        rows.append(pd.DataFrame({
            "candidate": candidate, "v5_branch": branch, "trading_date": entry.day,
            "decision_clock": entry.clock, "direction": np.where(entry.shares > 0, 1, -1),
            "entry_price": entry.price, "shares": entry.shares,
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def economic_tests():
    """User-requested fixed H1/H2 direct noise-band replacements; research only."""
    import review_checks as RC
    import r2_rules_study as RR
    environment = RC.setup()
    bars = environment["b"]
    _, baseline_s3, _ = RR.band_multipliers(bars)
    base_b, base_f = environment["PHb"], environment["PHf"]
    baseline = _portfolio_from_phase0(environment, {0: base_b[0]}, {0: base_f[0]})
    reference = pd.read_csv(TAB / "v5_phase_rank.csv").query("offset == 0")
    if len(reference) != 1 or not np.isclose(_sr(baseline[environment["om"].to_numpy()]), float(reference.OOS_SR.iloc[0]), atol=1e-12):
        raise AssertionError("current phase-0 baseline does not reproduce PR16 reference artifact")
    # Guard the source-transformed directional simulator: when both direction
    # multipliers equal incumbent s3 it must reproduce the phase-0 baseline.
    identity_b, identity_f = _phase0_paths(
        bars, environment["I"], (baseline_s3, baseline_s3), (baseline_s3, baseline_s3), directional=True
    )
    identity = _portfolio_from_phase0(environment, identity_b, identity_f)
    if not np.allclose(identity, baseline, atol=1e-12, rtol=0.0):
        raise AssertionError("directional entry simulator does not reproduce incumbent s3 baseline")
    mpf, _ = mpf_entry_multiplier(bars, baseline_s3)
    candidates = [("H1_SP_MPF", *_phase0_paths(bars, environment["I"], mpf, mpf, directional=False))]
    for proxy in ("sv_oc", "sv_cc", "sv_clv"):
        multipliers = signed_directional_multipliers(bars, baseline_s3, proxy)
        candidates.append((f"H2_{proxy.upper()}", *_phase0_paths(bars, environment["I"], multipliers, multipliers, directional=True)))
    rows, audits, bootstrap = [], [], {}
    mask = environment["om"].to_numpy()
    years = environment["days"].year
    for name, normal, late in candidates:
        candidate = _portfolio_from_phase0(environment, normal, late)
        delta, low, high, draws = _bootstrap_sr_delta(candidate, baseline, mask)
        bootstrap[name] = draws
        entries = _entry_audit(name, normal, late)
        from event_calendar import FOMC_DECISION
        fomc_days = set(pd.DatetimeIndex(FOMC_DECISION))
        if ((entries.v5_branch.eq("normal") & entries.trading_date.isin(fomc_days)) |
                (entries.v5_branch.eq("fomc_late") & ~entries.trading_date.isin(fomc_days))).any():
            raise AssertionError("economic audit includes the wrong FOMC branch")
        audits.append(entries)
        rows.append(dict(candidate=name, baseline_sr=_sr(baseline[mask]), candidate_sr=_sr(candidate[mask]),
                         delta_sr=delta, lo=low, hi=high, positive_bootstrap_p=float((draws <= 0.0).mean()),
                         dev_delta_sr=_sr(candidate[mask & (years <= 2022)]) - _sr(baseline[mask & (years <= 2022)]),
                         test_delta_sr=_sr(candidate[mask & (years >= 2023)]) - _sr(baseline[mask & (years >= 2023)]),
                         entry_count=len(entries), entry_days=entries.trading_date.nunique(),
                         baseline_reproduction="passed_v5_phase_rank_offset0",
                         status="exploratory_user_requested_direct_band_test"))
    result = pd.DataFrame(rows)
    h2 = result.candidate.str.startswith("H2_")
    if h2.any():
        from statsmodels.stats.multitest import multipletests
        result.loc[h2, "holm_h2_positive_p"] = multipletests(
            result.loc[h2, "positive_bootstrap_p"].to_numpy(), method="holm"
        )[1]
    return result, pd.concat(audits, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--economic", action="store_true", help="run the frozen H1/H2 direct band replacements")
    args = parser.parse_args()
    events = pd.read_csv(TAB / "spectral_breakout_events.csv", parse_dates=["trading_date", "check_timestamp", "entry_timestamp"])
    bars = load_bars("QQQ")
    table = build_feature_table(events, bars)
    ready = table[(table.feature_ready) & table.r30m.notna()].copy()
    groups = model_columns(ready)
    predictions_r30 = oof_models(ready, groups, target="r30m")
    metrics = model_metrics(ready, predictions_r30, target="r30m")
    h6_predictions = []
    h6_metrics = []
    for target in ("mfe30", "mae30"):
        prediction = oof_models(ready, {"M6": groups["M6"]}, target=target)
        h6_predictions.append(prediction)
        h6_metrics.append(model_metrics(ready, prediction, target=target))
    predictions = pd.concat([predictions_r30, *h6_predictions], ignore_index=True)
    metrics = pd.concat([metrics, *h6_metrics], ignore_index=True)
    TAB.mkdir(parents=True, exist_ok=True)
    table.to_csv(TAB / "spectral_breakout_event_features.csv", index=False)
    feature_summary(ready).to_csv(TAB / "spectral_breakout_feature_summary.csv", index=False)
    predictions.to_csv(TAB / "spectral_breakout_oof_predictions.csv", index=False)
    metrics.to_csv(TAB / "spectral_breakout_ablation.csv", index=False)
    if args.economic:
        economics, economic_events = economic_tests()
    else:
        economics = pd.DataFrame([{"candidate": "not_run", "status": "run with --economic after mechanism diagnostics"}])
        economic_events = pd.DataFrame()
    economics.to_csv(TAB / "spectral_breakout_economic.csv", index=False)
    economic_events.to_csv(TAB / "spectral_breakout_economic_events.csv", index=False)
    print("canonical", len(events), "feature-ready", len(ready), "days", ready.trading_date.nunique())
    print(metrics.round(6).to_string(index=False))
    print(economics.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
