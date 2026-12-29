"""Pure regression tests for preregistered MC2 mechanics."""
from __future__ import annotations

import os
os.environ.setdefault("ETFT_DATA", "/projects/sandbox/data")

import numpy as np
import pandas as pd

from thetadata_v5_surface_path_mixture import (
    constraint_system,
    crossing_from_slopes,
    directional_crossing_from_slopes,
    gate_table,
    surface_violation,
    weighted_crps,
)


def test_weighted_crps_degenerate_distribution():
    assert weighted_crps(np.array([2.0]), np.array([1.0]), 0.5) == 1.5


def test_put_crossing_uses_lower_tail():
    strikes = np.array([90.0, 100.0, 110.0])
    calls = np.array([20.0, 15.0, 11.0])  # slopes -0.5 and -0.4
    call_q = crossing_from_slopes(calls, strikes, 100.0)
    assert np.isclose(call_q, 0.45)
    assert np.isclose(directional_crossing_from_slopes(calls, strikes, 100.0, 1), call_q)
    assert np.isclose(directional_crossing_from_slopes(calls, strikes, 100.0, -1), 1.0 - call_q)


def test_known_call_curve_satisfies_price_cone():
    strikes = np.array([90.0, 100.0, 110.0])
    calls = np.array([20.0, 15.0, 11.0])
    assert surface_violation(calls, strikes, 110.0) == 0.0
    constraint, _, _ = constraint_system(strikes, 110.0)
    value = constraint.A @ calls
    assert np.all(value >= constraint.lb - 1e-12)
    assert np.all(value <= constraint.ub + 1e-12)


def test_gate_c_is_not_evaluated_when_gate_b_fails():
    n = 250
    events = pd.DataFrame({
        "surface_accepted": np.ones(n, dtype=bool),
        "surface_max_violation": np.zeros(n),
        "physical_scored": np.ones(n, dtype=bool),
        "mc2_crps": np.full(n, 0.02),
        "mc1_crps": np.full(n, 0.01),
        "mc2_cover80": np.full(n, 0.80),
        "mc2_cover90": np.full(n, 0.90),
        "mc2_cross_brier": np.full(n, 0.24),
        "mc1_cross_brier": np.full(n, 0.23),
    })
    gates, status = gate_table(events, None)
    assert status == {"A": True, "B": False, "C": False}
    assert list(gates[gates.gate == "C"].criterion) == ["prior_gates"]
