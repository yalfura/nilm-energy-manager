"""Natural cubic spline interpolation and uniform resampling.

The spline is built from scratch: the second derivatives at the knots are
found from a tridiagonal linear system solved with the Thomas algorithm.
"""

from __future__ import annotations

import numpy as np

from .data import validate_measurements


def thomas_solve(lower, diag, upper, rhs):
    """Solve a tridiagonal system with the Thomas algorithm.

    Parameters
    ----------
    lower : array_like
        Sub-diagonal, length ``n - 1``.
    diag : array_like
        Main diagonal, length ``n``.
    upper : array_like
        Super-diagonal, length ``n - 1``.
    rhs : array_like
        Right-hand side, length ``n``.

    Returns
    -------
    numpy.ndarray
        Solution vector of length ``n``.
    """
    a = np.asarray(lower, dtype=float)
    b = np.array(diag, dtype=float)
    c = np.asarray(upper, dtype=float)
    d = np.array(rhs, dtype=float)
    n = b.size
    if n == 0:
        return np.zeros(0)

    # Forward elimination.
    c_prime = np.zeros(max(n - 1, 0))
    d_prime = np.zeros(n)
    if n > 1:
        c_prime[0] = c[0] / b[0]
    d_prime[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i - 1] * c_prime[i - 1]
        if i < n - 1:
            c_prime[i] = c[i] / denom
        d_prime[i] = (d[i] - a[i - 1] * d_prime[i - 1]) / denom

    # Back substitution.
    x = np.zeros(n)
    x[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


class NaturalCubicSpline:
    """Natural cubic spline through the points ``(x_i, y_i)``.

    On each interval ``[x_i, x_{i+1}]`` with width ``h_i`` the spline is

    ``S(x) = M_i (x_{i+1}-x)^3 / (6 h_i) + M_{i+1} (x-x_i)^3 / (6 h_i)
    + (y_i/h_i - M_i h_i/6)(x_{i+1}-x) + (y_{i+1}/h_i - M_{i+1} h_i/6)(x-x_i)``

    where ``M_i = S''(x_i)`` and the natural end conditions set
    ``M_0 = M_n = 0``.
    """

    def __init__(self, x, y):
        x, y = _validate_xy(x, y)
        self.x = x
        self.y = y
        self.h = np.diff(x)
        self.m = self._second_derivatives()
        # Energy (integral) accumulated up to each knot, used by integrate().
        seg = self.h * (y[:-1] + y[1:]) / 2.0 - self.h ** 3 * (
            self.m[:-1] + self.m[1:]
        ) / 24.0
        self._knot_integral = np.concatenate(([0.0], np.cumsum(seg)))

    def _second_derivatives(self):
        n = self.x.size
        m = np.zeros(n)
        if n < 3:
            return m
        h = self.h
        slope = np.diff(self.y) / h
        rhs = 6.0 * (slope[1:] - slope[:-1])
        diag = 2.0 * (h[:-1] + h[1:])
        off = h[1:-1]
        m[1:-1] = thomas_solve(off, diag, off, rhs)
        return m

    def _locate(self, xq):
        xq = np.asarray(xq, dtype=float)
        if np.any(xq < self.x[0] - 1e-9) or np.any(xq > self.x[-1] + 1e-9):
            raise ValueError(
                f"Query outside data range [{self.x[0]}, {self.x[-1]}] s."
            )
        idx = np.searchsorted(self.x, xq, side="right") - 1
        return xq, np.clip(idx, 0, self.x.size - 2)

    def __call__(self, xq):
        """Evaluate the spline at ``xq`` (scalar or array)."""
        xq, i = self._locate(xq)
        x0, x1 = self.x[i], self.x[i + 1]
        y0, y1 = self.y[i], self.y[i + 1]
        m0, m1, h = self.m[i], self.m[i + 1], self.h[i]
        a = x1 - xq
        b = xq - x0
        value = (
            m0 * a ** 3 / (6 * h)
            + m1 * b ** 3 / (6 * h)
            + (y0 / h - m0 * h / 6) * a
            + (y1 / h - m1 * h / 6) * b
        )
        return float(value) if np.ndim(value) == 0 else value

    def integrate(self, xq):
        """Exact integral of the spline from ``x_0`` to ``xq``.

        Used to obtain a smooth cumulative-energy function ``E(t)`` that the
        secant method can be applied to.
        """
        xq, i = self._locate(xq)
        x0, x1 = self.x[i], self.x[i + 1]
        y0, y1 = self.y[i], self.y[i + 1]
        m0, m1, h = self.m[i], self.m[i + 1], self.h[i]
        a = x1 - xq
        b = xq - x0
        c0 = y0 / h - m0 * h / 6
        c1 = y1 / h - m1 * h / 6

        def antiderivative(aa, bb):
            return (
                -m0 * aa ** 4 / (24 * h)
                + m1 * bb ** 4 / (24 * h)
                - c0 * aa ** 2 / 2
                + c1 * bb ** 2 / 2
            )

        partial = antiderivative(a, b) - antiderivative(h, 0.0)
        value = self._knot_integral[i] + partial
        return float(value) if np.ndim(value) == 0 else value


def _validate_xy(x, y):
    """Validate x only; used when y may legitimately be negative."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or x.size < 2:
        raise ValueError("x and y must be 1-D arrays of equal length >= 2.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing.")
    return x, y


def resample_uniform(time, power, dt=1.0, method="spline"):
    """Resample irregular meter readings onto a uniform time grid.

    Parameters
    ----------
    method : {"spline", "linear"}
        ``"spline"`` uses the natural cubic spline; ``"linear"`` is kept as a
        baseline for comparison in the report.
    """
    t, p = validate_measurements(time, power)
    start = np.ceil(t[0] / dt) * dt
    grid = np.arange(start, t[-1] + 1e-9, dt)
    if method == "spline":
        values = NaturalCubicSpline(t, p)(grid)
    elif method == "linear":
        values = np.interp(grid, t, p)
    else:
        raise ValueError(f"Unknown resampling method '{method}'.")
    return grid, np.clip(values, 0.0, None)
