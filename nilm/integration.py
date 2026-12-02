"""Numerical integration of power to energy.

Composite trapezoidal and Simpson's 1/3 rules are implemented directly.
Energy is returned in joules (W*s); helpers convert to kWh and cost.
"""

from __future__ import annotations

import numpy as np

JOULES_PER_KWH = 3.6e6


def _uniform_step(x):
    x = np.asarray(x, dtype=float)
    steps = np.diff(x)
    if steps.size == 0:
        raise ValueError("At least two samples are needed to integrate.")
    if not np.allclose(steps, steps[0], rtol=1e-6, atol=1e-9):
        raise ValueError("Samples must be equally spaced for this rule.")
    return float(steps[0])


def trapezoid(y, dx=1.0):
    """Composite trapezoidal rule for equally spaced samples ``y``.

    ``I = dx * (y_0/2 + y_1 + ... + y_{n-1} + y_n/2)``
    """
    y = np.asarray(y, dtype=float)
    if y.size < 2:
        raise ValueError("At least two samples are needed to integrate.")
    return float(dx * (np.sum(y) - 0.5 * (y[0] + y[-1])))


def simpson(y, dx=1.0):
    """Composite Simpson's 1/3 rule for equally spaced samples ``y``.

    ``I = dx/3 * (y_0 + 4 y_1 + 2 y_2 + 4 y_3 + ... + 4 y_{n-1} + y_n)``

    Simpson's 1/3 rule needs an even number of intervals. If the count is
    odd, the last three intervals are integrated with Simpson's 3/8 rule so
    the whole series keeps fourth-order accuracy.
    """
    y = np.asarray(y, dtype=float)
    n = y.size - 1  # number of intervals
    if n < 1:
        raise ValueError("At least two samples are needed to integrate.")
    if n == 1:
        return trapezoid(y, dx)
    if n % 2 == 0:
        return _simpson_even(y, dx)
    if n == 3:
        return _simpson_38(y, dx)
    return _simpson_even(y[:-3], dx) + _simpson_38(y[-4:], dx)


def _simpson_even(y, dx):
    return float(dx / 3.0 * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2])
                             + 2.0 * np.sum(y[2:-1:2])))


def _simpson_38(y, dx):
    return float(3.0 * dx / 8.0 * (y[0] + 3.0 * y[1] + 3.0 * y[2] + y[3]))


def integrate_samples(x, y, rule="simpson"):
    """Integrate samples ``y(x)`` on a uniform grid with the chosen rule."""
    dx = _uniform_step(x)
    if rule == "simpson":
        return simpson(y, dx)
    if rule == "trapezoid":
        return trapezoid(y, dx)
    raise ValueError(f"Unknown rule '{rule}'.")


def integrate_function(func, a, b, n=100, rule="simpson"):
    """Integrate a callable ``func`` on ``[a, b]`` using ``n`` intervals."""
    if n < 1:
        raise ValueError("n must be at least 1.")
    x = np.linspace(a, b, n + 1)
    y = np.asarray(func(x), dtype=float) * np.ones_like(x)
    dx = (b - a) / n
    if rule == "simpson":
        return simpson(y, dx)
    if rule == "trapezoid":
        return trapezoid(y, dx)
    raise ValueError(f"Unknown rule '{rule}'.")


def cumulative_trapezoid(y, dx=1.0):
    """Running trapezoidal integral; the first element is zero."""
    y = np.asarray(y, dtype=float)
    increments = dx * (y[1:] + y[:-1]) / 2.0
    return np.concatenate(([0.0], np.cumsum(increments)))


def percent_difference(a, b):
    """Percentage difference of ``a`` relative to ``b``."""
    if b == 0:
        raise ZeroDivisionError("Reference value is zero.")
    return 100.0 * (a - b) / b


def joules_to_kwh(energy_j):
    """Convert joules to kilowatt-hours."""
    return energy_j / JOULES_PER_KWH


def kwh_to_joules(energy_kwh):
    """Convert kilowatt-hours to joules."""
    return energy_kwh * JOULES_PER_KWH


def energy_cost(energy_j, tariff_per_kwh):
    """Electricity cost of ``energy_j`` joules at ``tariff_per_kwh``."""
    if tariff_per_kwh < 0:
        raise ValueError("Tariff must be non-negative.")
    return joules_to_kwh(energy_j) * tariff_per_kwh


def compare_rules(x, y):
    """Return trapezoid and Simpson integrals and their % difference."""
    trap = integrate_samples(x, y, "trapezoid")
    simp = integrate_samples(x, y, "simpson")
    diff = percent_difference(trap, simp) if simp != 0 else 0.0
    return trap, simp, diff
