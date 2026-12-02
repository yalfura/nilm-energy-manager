"""Event labelling, least-squares rating estimation and disaggregation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .appliances import DEFAULT_LIBRARY, Appliance, nearest_appliance
from .events import (DEFAULT_THRESHOLD_W, DEFAULT_WINDOW, RINGING_RATIO,
                     detect_events)
from .integration import simpson, trapezoid


def gaussian_elimination(matrix, rhs):
    """Solve ``A x = b`` by Gaussian elimination with partial pivoting."""
    a = np.array(matrix, dtype=float)
    b = np.array(rhs, dtype=float)
    n = b.size
    if a.shape != (n, n):
        raise ValueError("Matrix must be square and match the RHS length.")
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(a[col:, col])))
        if abs(a[pivot, col]) < 1e-12:
            raise np.linalg.LinAlgError("Matrix is singular.")
        if pivot != col:
            a[[col, pivot]] = a[[pivot, col]]
            b[[col, pivot]] = b[[pivot, col]]
        for row in range(col + 1, n):
            factor = a[row, col] / a[col, col]
            a[row, col:] -= factor * a[col, col:]
            b[row] -= factor * b[col]
    x = np.zeros(n)
    for row in range(n - 1, -1, -1):
        x[row] = (b[row] - a[row, row + 1:] @ x[row + 1:]) / a[row, row]
    return x


def least_squares(design, target):
    """Linear least squares via the normal equations ``AᵀA x = Aᵀb``."""
    a = np.asarray(design, dtype=float)
    b = np.asarray(target, dtype=float)
    return gaussian_elimination(a.T @ a, a.T @ b)


class EventLabeler:
    """Assigns each switching event to an appliance.

    Uses the *switch continuity* idea of Hart (1992): an ON step is matched
    to the nearest-rated appliance that is currently off, and an OFF step to
    the nearest-rated appliance that is currently running.
    """

    def __init__(self, library=DEFAULT_LIBRARY, ratings=None):
        self.library = {a.name: a for a in library}
        if ratings:
            for name, rating in ratings.items():
                self.library[name] = Appliance(name, rating)
        self.running = set()
        self.initially_on = set()

    def label(self, event):
        """Return a copy of ``event`` with its ``appliance`` field set."""
        if event.delta > 0:
            pool = [a for n, a in self.library.items()
                    if n not in self.running]
            match = nearest_appliance(event.delta, pool or
                                      list(self.library.values()))
            self.running.add(match.name)
        else:
            pool = [self.library[n] for n in self.running]
            if pool:
                match = nearest_appliance(event.delta, pool)
            else:
                # An OFF with nothing running: the appliance was already on
                # when monitoring started.
                match = nearest_appliance(event.delta,
                                          list(self.library.values()))
                self.initially_on.add(match.name)
            self.running.discard(match.name)
        return replace(event, appliance=match.name)


def state_matrix(n_samples, events, names, initially_on=()):
    """Build the 0/1 on-state matrix ``S`` (samples x appliances)."""
    column = {name: j for j, name in enumerate(names)}
    states = np.zeros((n_samples, len(names)))
    for name in initially_on:
        if name in column:
            states[:, column[name]] = 1.0
    for event in events:
        j = column[event.appliance]
        states[event.index + 1:, j] = 1.0 if event.delta > 0 else 0.0
    return states


@dataclass
class DisaggregationResult:
    """Everything produced by one offline NILM run."""

    time: np.ndarray
    power: np.ndarray
    events: list
    names: list
    states: np.ndarray
    baseline: float
    ratings: dict
    residual_rms: float
    appliance_power: dict = field(default_factory=dict)

    def running_at(self, index):
        """Names of appliances on at sample ``index``."""
        return [n for j, n in enumerate(self.names)
                if self.states[index, j] > 0.5]

    def energy_by_appliance(self, rule="simpson"):
        """Energy (J) of the baseline and each identified appliance."""
        dt = float(self.time[1] - self.time[0])
        integrate = simpson if rule == "simpson" else trapezoid
        out = {"Base load": integrate(np.full(self.time.size, self.baseline),
                                      dt)}
        for name, series in self.appliance_power.items():
            out[name] = integrate(series, dt)
        return out


class Disaggregator:
    """Offline NILM: detect events, label them and fit appliance ratings."""

    def __init__(self, library=DEFAULT_LIBRARY,
                 threshold=DEFAULT_THRESHOLD_W, window=DEFAULT_WINDOW,
                 refine_passes=1, ringing_ratio=RINGING_RATIO):
        self.library = tuple(library)
        self.threshold = threshold
        self.window = window
        self.ringing_ratio = ringing_ratio
        self.refine_passes = refine_passes

    def fit(self, time, power):
        """Run the full pipeline on uniformly sampled ``(time, power)``."""
        t = np.asarray(time, dtype=float)
        p = np.asarray(power, dtype=float)
        raw_events = detect_events(t, p, self.threshold, self.window,
                                   self.ringing_ratio)

        ratings = None
        for _ in range(self.refine_passes + 1):
            labeler = EventLabeler(self.library, ratings)
            events = [labeler.label(e) for e in raw_events]
            names = sorted({e.appliance for e in events},
                           key=lambda n: labeler.library[n].rating)
            states = state_matrix(t.size, events, names,
                                  labeler.initially_on)
            design = np.column_stack((np.ones(t.size), states))
            coef = least_squares(design, p)
            ratings = dict(zip(names, coef[1:]))

        residual = p - design @ coef
        result = DisaggregationResult(
            time=t, power=p, events=events, names=names, states=states,
            baseline=float(coef[0]), ratings=ratings,
            residual_rms=float(np.sqrt(np.mean(residual ** 2))),
        )
        result.appliance_power = {
            n: ratings[n] * states[:, j] for j, n in enumerate(names)
        }
        return result
