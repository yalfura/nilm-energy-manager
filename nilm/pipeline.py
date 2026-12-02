"""High-level offline analysis that ties the numerical methods together."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .appliances import DEFAULT_LIBRARY
from .controller import BudgetController
from .estimation import Disaggregator, least_squares
from .events import DEFAULT_THRESHOLD_W
from .integration import compare_rules, cumulative_trapezoid
from .interpolation import NaturalCubicSpline, resample_uniform
from .rootfinding import budget_crossing_time, forecast_crossing_time

DEFAULT_PRIORITY = ("Electric kettle", "Washing machine", "Television",
                    "Microwave oven", "LED lighting")


@dataclass
class BudgetOutcome:
    """Result of the energy-budget analysis."""

    budget_j: float
    reached: bool
    crossing_time: float = None
    secant_iterations: int = 0
    forecast: bool = False
    running: tuple = ()
    action: object = None


@dataclass
class OfflineAnalysis:
    """Bundle of every offline result shown by the CLI and the report."""

    raw_time: np.ndarray
    raw_power: np.ndarray
    spline: NaturalCubicSpline
    grid: np.ndarray
    grid_power: np.ndarray
    nilm: object
    energy_trapezoid: float
    energy_simpson: float
    rule_difference_pct: float
    cumulative: np.ndarray
    budget: BudgetOutcome = None


def analyse(time, power, dt=1.0, library=DEFAULT_LIBRARY,
            threshold=DEFAULT_THRESHOLD_W, budget_j=None,
            priority=DEFAULT_PRIORITY):
    """Run the full offline pipeline on validated meter readings."""
    spline = NaturalCubicSpline(time, power)
    grid, grid_power = resample_uniform(time, power, dt)
    nilm = Disaggregator(library, threshold=threshold).fit(grid, grid_power)
    trap, simp, diff = compare_rules(grid, grid_power)
    cumulative = cumulative_trapezoid(grid_power, dt)
    analysis = OfflineAnalysis(time, power, spline, grid, grid_power, nilm,
                               trap, simp, diff, cumulative)
    if budget_j is not None:
        analysis.budget = evaluate_budget(analysis, budget_j, priority)
    return analysis


def evaluate_budget(analysis, budget_j, priority=DEFAULT_PRIORITY,
                    trend_window=300.0):
    """Find (or forecast) when the energy budget is reached.

    If the recorded energy passes the budget, the secant method is applied
    to the spline's exact integral ``E(t)`` between the two samples that
    bracket the crossing. Otherwise a straight line ``P = a + b t`` is
    fitted to the last ``trend_window`` seconds by least squares and the
    secant method forecasts the crossing.
    """
    grid, cumulative = analysis.grid, analysis.cumulative
    spline = analysis.spline
    offset = spline.integrate(grid[0])

    def energy(t):
        return spline.integrate(t) - offset

    if cumulative[-1] >= budget_j:
        k = int(np.argmax(cumulative >= budget_j))
        lo, hi = grid[max(k - 1, 0)], grid[k]
        result = budget_crossing_time(energy, budget_j, lo, hi)
        running = tuple(analysis.nilm.running_at(k))
        controller = BudgetController(budget_j, priority)
        action = controller.check(float(grid[k]), float(cumulative[k]),
                                  running)
        return BudgetOutcome(budget_j, True, result.root, result.iterations,
                             False, running, action)

    mask = grid >= grid[-1] - trend_window
    design = np.column_stack((np.ones(mask.sum()), grid[mask]))
    a, b = least_squares(design, analysis.grid_power[mask])
    when = forecast_crossing_time(float(grid[-1]), float(cumulative[-1]),
                                  a, b, budget_j)
    return BudgetOutcome(budget_j, False, when, 0, True,
                         tuple(analysis.nilm.running_at(grid.size - 1)))
