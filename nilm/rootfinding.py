"""Secant method and energy-budget crossing time."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class RootFindingError(RuntimeError):
    """Raised when the secant iteration cannot continue or converge."""


@dataclass
class SecantResult:
    """Outcome of a secant-method solve."""

    root: float
    iterations: int
    converged: bool
    history: list = field(default_factory=list)


def secant(func, x0, x1, tol=1e-8, max_iter=50):
    """Find a root of ``func`` with the secant method.

    ``x_{k+1} = x_k - f(x_k) (x_k - x_{k-1}) / (f(x_k) - f(x_{k-1}))``

    The iteration stops when ``|x_{k+1} - x_k| < tol``.
    """
    f0, f1 = func(x0), func(x1)
    history = [x0, x1]
    for iteration in range(1, max_iter + 1):
        denom = f1 - f0
        if denom == 0:
            if f1 == 0:
                return SecantResult(x1, iteration, True, history)
            raise RootFindingError("Secant slope is zero; cannot continue.")
        x2 = x1 - f1 * (x1 - x0) / denom
        history.append(x2)
        if abs(x2 - x1) < tol:
            return SecantResult(x2, iteration, True, history)
        x0, f0 = x1, f1
        x1, f1 = x2, func(x2)
    raise RootFindingError(
        f"Secant method did not converge in {max_iter} iterations."
    )


def budget_crossing_time(energy_fn, budget_j, t_lo, t_hi, tol=1e-8):
    """Time at which ``energy_fn(t)`` reaches ``budget_j``.

    ``t_lo`` and ``t_hi`` are the two starting points of the secant method;
    they are normally the samples either side of the crossing. Iterates are
    clipped to ``[t_lo, t_hi]`` because cumulative energy is monotone, so
    the root always lies in that interval.
    """
    def residual(t):
        return energy_fn(float(np.clip(t, t_lo, t_hi))) - budget_j

    result = secant(residual, t_lo, t_hi, tol=tol)
    result.root = float(np.clip(result.root, t_lo, t_hi))
    return result


def forecast_crossing_time(t_now, energy_now, slope_a, slope_b, budget_j):
    """Forecast when a budget will be reached for ``P(t) = a + b t``.

    The energy from now on is ``E(t) = E_now + a (t - t_now)
    + b/2 (t^2 - t_now^2)`` and the secant method solves
    ``E(t) = budget``. Returns ``None`` if power is not positive.
    """
    remaining = budget_j - energy_now
    if remaining <= 0:
        return t_now
    p_now = slope_a + slope_b * t_now
    if p_now <= 0:
        return None

    def residual(t):
        return (energy_now + slope_a * (t - t_now)
                + 0.5 * slope_b * (t ** 2 - t_now ** 2) - budget_j)

    guess = t_now + remaining / p_now
    try:
        result = secant(residual, t_now, guess)
    except RootFindingError:
        return None
    return result.root if result.root >= t_now else None
