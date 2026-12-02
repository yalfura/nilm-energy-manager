"""Requirement 2: spline values match measured data within 0.001 W."""

import numpy as np
import pytest

from nilm.data import load_csv
from nilm.interpolation import NaturalCubicSpline, resample_uniform, \
    thomas_solve
from nilm.cli import SAMPLE_CSV

TOLERANCE_W = 1e-3


def test_spline_reproduces_every_measurement_of_sample_data():
    t, p = load_csv(SAMPLE_CSV)        # 3601 jittered readings
    spline = NaturalCubicSpline(t, p)
    error = np.max(np.abs(spline(t) - p))
    assert error < TOLERANCE_W


def test_spline_reproduces_irregular_random_data():
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.uniform(0.3, 2.0, 200))
    p = rng.uniform(0.0, 3000.0, 200)
    assert np.max(np.abs(NaturalCubicSpline(t, p)(t) - p)) < TOLERANCE_W


def test_natural_spline_is_exact_for_straight_lines():
    t = np.linspace(0, 10, 11)
    p = 200.0 + 50.0 * t
    xq = np.linspace(0, 10, 101)
    np.testing.assert_allclose(NaturalCubicSpline(t, p)(xq),
                               200 + 50 * xq, atol=1e-9)


def test_spline_error_shrinks_with_finer_knots():
    errors = []
    for n in (10, 20, 40):
        x = np.linspace(0, np.pi, n + 1)
        xq = np.linspace(0.5, np.pi - 0.5, 400)      # away from the ends
        errors.append(np.max(np.abs(NaturalCubicSpline(x, np.sin(x))(xq)
                                    - np.sin(xq))))
    assert errors[0] > errors[1] > errors[2]
    assert errors[1] / errors[2] > 10      # close to fourth order inside


def test_spline_integral_matches_analytic():
    x = np.linspace(0, np.pi, 201)
    spline = NaturalCubicSpline(x, 500 + 300 * np.sin(x))
    assert spline.integrate(np.pi) == pytest.approx(500 * np.pi + 600,
                                                    rel=1e-6)


def test_thomas_matches_dense_solver():
    rng = np.random.default_rng(2)
    n = 30
    lower, upper = rng.uniform(0, 1, n - 1), rng.uniform(0, 1, n - 1)
    diag = 3 + rng.uniform(0, 1, n)
    rhs = rng.normal(size=n)
    dense = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
    np.testing.assert_allclose(thomas_solve(lower, diag, upper, rhs),
                               np.linalg.solve(dense, rhs), atol=1e-12)


def test_query_outside_range_is_rejected():
    spline = NaturalCubicSpline([0, 1, 2, 3], [1, 2, 3, 4])
    with pytest.raises(ValueError):
        spline(3.5)


def test_resampling_produces_uniform_grid():
    t = np.array([0.0, 0.9, 2.2, 2.8, 4.1, 5.0])
    grid, values = resample_uniform(t, 100 + 10 * t)
    np.testing.assert_allclose(np.diff(grid), 1.0)
    np.testing.assert_allclose(values, 100 + 10 * grid, atol=1e-9)
