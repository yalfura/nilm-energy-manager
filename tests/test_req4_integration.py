"""Requirement 4: both rules within 1 % of 2170.80 J for the test function."""

import numpy as np
import pytest

from nilm.integration import (cumulative_trapezoid, energy_cost,
                              integrate_function, joules_to_kwh,
                              percent_difference, simpson, trapezoid)

EXACT_J = 500 * np.pi + 600          # = 2170.796... J


def power(t):
    return 500 + 300 * np.sin(t)


def test_both_rules_within_one_percent_and_printed(capsys):
    trap = integrate_function(power, 0, np.pi, n=100, rule="trapezoid")
    simp = integrate_function(power, 0, np.pi, n=100, rule="simpson")
    diff = percent_difference(trap, simp)
    print(f"Trapezoid: {trap:.4f} J  Simpson: {simp:.4f} J  "
          f"difference: {diff:.5f} %")

    assert abs(trap - EXACT_J) / EXACT_J < 0.01
    assert abs(simp - EXACT_J) / EXACT_J < 0.01
    assert round(EXACT_J, 2) == pytest.approx(2170.80)
    assert "Trapezoid" in capsys.readouterr().out


def test_convergence_orders():
    def err(rule, n):
        return abs(integrate_function(power, 0, np.pi, n, rule) - EXACT_J)

    trap_ratio = err("trapezoid", 20) / err("trapezoid", 40)
    simp_ratio = err("simpson", 20) / err("simpson", 40)
    assert trap_ratio == pytest.approx(4, rel=0.05)     # O(h^2)
    assert simp_ratio == pytest.approx(16, rel=0.05)    # O(h^4)


def test_simpson_handles_odd_interval_count():
    x = np.linspace(0, 3, 8)           # 7 intervals
    assert simpson(x ** 3, x[1] - x[0]) == pytest.approx(3 ** 4 / 4)


def test_constant_power_energy_and_cost():
    y = np.full(3601, 1000.0)         # 1 kW for one hour
    assert trapezoid(y, 1.0) == pytest.approx(3.6e6)
    assert joules_to_kwh(simpson(y, 1.0)) == pytest.approx(1.0)
    assert energy_cost(3.6e6, 50.0) == pytest.approx(50.0)
    assert cumulative_trapezoid(y)[-1] == pytest.approx(3.6e6)
