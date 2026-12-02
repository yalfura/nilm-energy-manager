"""Finite-difference derivative and switching-event detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_THRESHOLD_W = 50.0
DEFAULT_WINDOW = 3
#: A candidate this many times smaller than a neighbouring event is treated
#: as interpolation ringing (cubic-spline overshoot at a step) and dropped.
RINGING_RATIO = 10.0


@dataclass(frozen=True)
class Event:
    """A detected step change in aggregate power.

    ``index`` is the last sample *before* the step and ``time`` the midpoint
    between that sample and the next one, which is the best estimate of the
    switching instant when it is unknown inside the sampling interval.
    """

    index: int
    time: float
    delta: float
    appliance: str = ""

    @property
    def kind(self):
        """``"ON"`` for a rising step, ``"OFF"`` for a falling step."""
        return "ON" if self.delta > 0 else "OFF"


def derivative(y, dx=1.0):
    """Finite-difference estimate of ``dy/dx`` on a uniform grid.

    Second-order central differences inside the series,
    ``(y_{k+1} - y_{k-1}) / (2 dx)``, and first-order forward / backward
    differences at the two ends.
    """
    y = np.asarray(y, dtype=float)
    if y.size < 2:
        raise ValueError("At least two samples are needed.")
    d = np.empty_like(y)
    d[0] = (y[1] - y[0]) / dx
    d[-1] = (y[-1] - y[-2]) / dx
    if y.size > 2:
        d[1:-1] = (y[2:] - y[:-2]) / (2.0 * dx)
    return d


def forward_difference(y, dx=1.0):
    """Forward differences ``(y_{k+1} - y_k) / dx`` (length ``n - 1``)."""
    y = np.asarray(y, dtype=float)
    return np.diff(y) / dx


def detect_events(time, power, threshold=DEFAULT_THRESHOLD_W,
                  window=DEFAULT_WINDOW, ringing_ratio=RINGING_RATIO):
    """Detect appliance switching events in uniformly sampled power.

    Algorithm
    ---------
    1. Compute the central difference ``D_k = P_{k+1} - P_{k-1}``
       (``= 2 dt * dP/dt``) and flag samples with ``|D_k| > threshold``.
       Unlike a forward difference, ``D_k`` sees the whole step even when
       resampling splits it across two grid points.
    2. Merge neighbouring flags of the same sign into one candidate.
    3. Measure the step size as
       ``median(window after) - median(window before)``. The median ignores
       a single outlying sample, so candidates whose step size is below the
       threshold are rejected; this removes one-sample spikes and
       interpolation ringing.
    4. Place the event at the largest forward difference inside the
       candidate, half a sample after that sample.
    5. Drop a candidate lying within ``window`` samples of an event at least
       ``ringing_ratio`` times larger: a cubic spline overshoots on both
       sides of a large step, and those ripples are not real switching.
       Pass ``ringing_ratio=None`` to disable this step.

    Only candidates with a full window on both sides are reported, which
    is what makes the same function usable in real time.
    """
    t = np.asarray(time, dtype=float)
    p = np.asarray(power, dtype=float)
    if t.size != p.size:
        raise ValueError("time and power must have the same length.")
    if t.size < 2 * window + 1:
        return []
    dt = float(np.median(np.diff(t)))
    forward = forward_difference(p, 1.0)        # P_{k+1} - P_k
    central = np.zeros(p.size)
    central[1:-1] = p[2:] - p[:-2]              # P_{k+1} - P_{k-1}
    flags = np.flatnonzero(np.abs(central) > threshold)

    events = []
    k = 0
    while k < flags.size:
        start = flags[k]
        sign = np.sign(central[start])
        end = start
        while (k + 1 < flags.size and flags[k + 1] == end + 1
               and np.sign(central[flags[k + 1]]) == sign):
            k += 1
            end = flags[k]
        k += 1

        before_lo = start - window + 1
        after_hi = end + 1 + window
        if before_lo < 0 or after_hi > p.size:
            continue
        delta = (np.median(p[end + 1:after_hi])
                 - np.median(p[before_lo:start + 1]))
        if abs(delta) < threshold or np.sign(delta) != sign:
            continue
        lo = max(start - 1, 0)
        peak = lo + int(np.argmax(sign * forward[lo:end + 1]))
        events.append(Event(index=int(peak),
                            time=float(t[peak] + dt / 2.0),
                            delta=float(delta)))
    if ringing_ratio is None:
        return events
    return suppress_ringing(events, window, ringing_ratio)


def suppress_ringing(events, window=DEFAULT_WINDOW, ratio=RINGING_RATIO):
    """Remove small events that sit next to a much larger one."""
    kept = []
    for event in events:
        ripple = any(
            other is not event
            and abs(other.index - event.index) <= window
            and abs(other.delta) >= ratio * abs(event.delta)
            for other in events)
        if not ripple:
            kept.append(event)
    return kept
