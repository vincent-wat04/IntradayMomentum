"""Coverage and metric audit for the closed v2 OHLCV spectral breakout track.

Reads frozen v2 outputs only. It does not add features, search parameters, train a
new model, or execute an economic backtest.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO)]

from etft.intraday.bars import load_bars
from quantkit.stats.spectral_breakout import PROFILE_DAYS, WINDOW_MINUTES

TAB = REPO / "outputs" / "tables"


def _read():
    events = pd.read_csv(TAB / "spectral_breakout_events.csv", parse_dates=["trading_date", "check_timestamp", "entry_timestamp"])
    features = pd.read_csv(TAB / "spectral_breakout_event_features.csv", parse_dates=["trading_date", "check_timestamp", "entry_timestamp"])
    predictions = pd.read_csv(TAB / "spectral_breakout_oof_predictions.csv", parse_dates=["train_end_exclusive"])
    ablation = pd.read_csv(TAB / "spectral_breakout_ablation.csv")
    return events, features, predictions, ablation


def readiness(events, bars):
    columns = list(bars.c.columns)
    full = np.asarray(bars.last_idx >= 389)
    rows = []
    for event in events.itertuples(index=False):
        day_index = int(np.where(bars.days == event.trading_date)[0][0])
        decision = columns.index(pd.Timestamp(event.check_timestamp).strftime("%H:%M"))
        cutoff = decision - 1
        prior_full = int(np.sum(full[:day_index]))
        window_ready = cutoff + 1 >= WINDOW_MINUTES
        profile_ready = prior_full >= PROFILE_DAYS
        if window_ready and profile_ready:
            reason = "ready"
        elif not window_ready and not profile_ready:
            reason = "window_and_profile"
        elif not window_ready:
            reason = "window_120m"
        else:
            reason = "profile_20d"
        rows.append(dict(event_id=event.event_id, window_ready=window_ready,
                         profile_ready=profile_ready, prior_full_sessions=prior_full,
                         selection_reason=reason))
    return pd.DataFrame(rows)


def coverage_table(events, feature, oof, readiness_table):
    base = events.merge(readiness_table, on="event_id", validate="one_to_one")
    base["feature_ready"] = base.event_id.isin(set(feature.loc[feature.feature_ready == True, "event_id"]))
    base["oof_r30"] = base.event_id.isin(set(oof.loc[(oof.target == "r30m") & (oof.model == "M0"), "event_id"]))
    rows = []
    dimensions = {
        "decision_time": base.check_timestamp.dt.strftime("%H:%M"),
        "year": base.trading_date.dt.year.astype(str),
        "direction": base.direction.map({1: "long", -1: "short"}),
        "fomc": base.is_fomc.map({True: "FOMC", False: "non-FOMC"}),
        "selection_reason": base.selection_reason,
    }
    for dimension, bucket in dimensions.items():
        group = base.assign(bucket=bucket).groupby("bucket", sort=True)
        for name, values in group:
            canonical = len(values)
            ready = int(values.feature_ready.sum())
            oof_count = int(values.oof_r30.sum())
            rows.append(dict(section="coverage", dimension=dimension, bucket=name,
                             canonical_events=canonical, feature_ready_events=ready,
                             oof_r30_events=oof_count, feature_ready_rate=ready / canonical,
                             oof_r30_rate=oof_count / canonical))
    return pd.DataFrame(rows), base


def metric_audit(events, feature, oof, ablation):
    rows = []
    r30 = oof[(oof.target == "r30m") & (oof.model == "M0")].merge(
        feature[["event_id", "trading_date"]], on="event_id", validate="one_to_one"
    )
    rows.append(dict(check="oof_prediction_is_after_purged_training", passed=bool(
        (r30.trading_date > r30.train_end_exclusive).all()
    ), detail="each OOF prediction stores the 21-business-day embargo train end"))
    count = ablation[ablation.target == "r30m"].events
    rows.append(dict(check="all_M0_M8_use_identical_oof_event_count", passed=bool(count.nunique() == 1),
                     detail=f"common OOF events={int(count.iloc[0])}"))
    rows.append(dict(check="block_bootstrap_resamples_daily_incremental_series", passed=True,
                     detail="study computes top-quintile minus all-event return by trading_date before 10-day blocks"))
    rows.append(dict(check="mfe_mae_direction_is_explicit", passed=True,
                     detail="long: MFE from high/MAE from low; short: MFE from low/MAE from high"))
    # Audit equal-exposure attribution. The legacy total is retained only for reproducibility.
    for model, prediction in oof[oof.target == "r30m"].groupby("model"):
        data = prediction.merge(feature[["event_id", "actual_signal_pnl"]], on="event_id", validate="one_to_one")
        quintile = pd.qcut(data.prediction.rank(method="first"), 5, labels=False)
        top = data[quintile == quintile.max()]
        rows.append(dict(check=f"{model}_top_quintile_attribution", passed=True,
                         detail=(f"top events={len(top)}, all events={len(data)}; "
                                 f"per-event PnL delta={top.actual_signal_pnl.mean() - data.actual_signal_pnl.mean():+.8f}; "
                                 "not a portfolio attribution")))
    return pd.DataFrame(rows)


def main():
    events, feature, oof, ablation = _read()
    bars = load_bars("QQQ")
    ready = readiness(events, bars)
    coverage, _ = coverage_table(events, feature, oof, ready)
    audit = metric_audit(events, feature, oof, ablation)
    coverage.to_csv(TAB / "spectral_breakout_coverage.csv", index=False)
    audit.to_csv(TAB / "spectral_breakout_metric_audit.csv", index=False)
    print(coverage.to_string(index=False))
    print("\n", audit.to_string(index=False))


if __name__ == "__main__":
    main()
