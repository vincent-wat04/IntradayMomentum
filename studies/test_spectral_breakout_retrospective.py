"""Regression checks for v2 coverage and metric retrospective outputs."""
from __future__ import annotations

import os
os.environ.setdefault("ETFT_DATA", "/projects/sandbox/data")
os.environ.setdefault("HF_DATA", "/projects/sandbox/data_hf")

from spectral_breakout_retrospective import _read, coverage_table, metric_audit, readiness
from etft.intraday.bars import load_bars


def test_coverage_reproduces_frozen_population_counts():
    events, features, predictions, ablation = _read()
    table = readiness(events, load_bars("QQQ"))
    coverage, base = coverage_table(events, features, predictions, table)
    assert len(base) == 733
    assert int(base.feature_ready.sum()) == 166
    assert int(base.oof_r30.sum()) == 86
    early = coverage[(coverage.dimension == "decision_time") & coverage.bucket.isin(["10:00", "10:30", "11:00", "11:30"])]
    assert (early.feature_ready_events == 0).all()


def test_metric_audit_confirms_purged_oof_and_common_models():
    events, features, predictions, ablation = _read()
    audit = metric_audit(events, features, predictions, ablation)
    assert audit.loc[audit.check == "oof_prediction_is_after_purged_training", "passed"].iloc[0]
    assert audit.loc[audit.check == "all_M0_M8_use_identical_oof_event_count", "passed"].iloc[0]
