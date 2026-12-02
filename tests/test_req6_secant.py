"""Requirement 6: secant time within 0.01 s of 10.697 s (P = 200 + 50t)."""

import numpy as np
import pytest

from nilm.integration import integrate_function
from nilm.rootfinding import (RootFindingError, budget_crossing_time,
                              forecast_crossing_time, secant)

BUDGET_J = 5000.0
EXACT_S = -4 + np.sqrt(216)       # root of 25 t^2 + 200 t - 5000 = 0


def energy(t):
    """Cumulative energy E(t) from Simpson's rule (100 intervals)."""
    return integrate_function(lambda x: 200 + 50 * x, 0.0, t, n=100)


def test_secant_budget_time():
    result = secant(lambda t: energy(t) - BUDGET_J, 0.0, 20.0)
    assert result.converged
    assert abs(result.root - 10.697) < 0.01
    assert result.root == pytest.approx(EXACT_S, abs=1e-6)


def test_budget_crossing_helper_and_forecast():
    result = budget_crossing_time(energy, BUDGET_J, 10.0, 11.0)
    assert abs(result.root - 10.697) < 0.01
    forecast = forecast_crossing_time(0.0, 0.0, 200.0, 50.0, BUDGET_J)
    assert abs(forecast - 10.697) < 0.01


def test_secant_converges_superlinearly():
    result = secant(lambda x: x ** 2 - 2, 1.0, 2.0, tol=1e-12)
    assert result.root == pytest.approx(np.sqrt(2), abs=1e-12)
    assert result.iterations <= 8


def test_secant_reports_zero_slope():
    with pytest.raises(RootFindingError):
        secant(lambda x: 1.0, 0.0, 1.0)
