"""Real-time (sample-by-sample) NILM processing and closed-loop control."""

from __future__ import annotations

import time as _time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .appliances import DEFAULT_LIBRARY
from .estimation import EventLabeler
from .events import DEFAULT_THRESHOLD_W, DEFAULT_WINDOW, detect_events
from .interpolation import NaturalCubicSpline


@dataclass
class StepResult:
    """What happened while processing one meter reading."""

    time: float
    new_samples: list
    events: list
    energy_j: float
    running: list
    action: object = None
    elapsed_ms: float = 0.0


@dataclass
class RealTimeLog:
    """History collected during a streaming run."""

    grid_time: list = field(default_factory=list)
    grid_power: list = field(default_factory=list)
    energy_j: list = field(default_factory=list)
    events: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    elapsed_ms: list = field(default_factory=list)


class RealTimeNILM:
    """Processes meter readings one at a time.

    For every new reading the processor

    1. fits a natural cubic spline to the most recent raw readings and
       evaluates it on the uniform grid (interpolation / resampling),
    2. runs finite-difference event detection on the newest part of the
       uniform series and labels any confirmed event,
    3. adds the new trapezoid slices to the cumulative energy, and
    4. asks the budget controller whether a load must be shed.
    """

    def __init__(self, library=DEFAULT_LIBRARY, dt=1.0,
                 threshold=DEFAULT_THRESHOLD_W, window=DEFAULT_WINDOW,
                 buffer_size=16, controller=None):
        self.dt = dt
        self.threshold = threshold
        self.window = window
        self.controller = controller
        self.labeler = EventLabeler(library)
        self.raw_t = deque(maxlen=buffer_size)
        self.raw_p = deque(maxlen=buffer_size)
        self.grid_t = []
        self.grid_p = []
        self.energy_j = 0.0
        self.next_tick = None
        self.last_event_index = -1
        self.log = RealTimeLog()

    def process(self, t, p):
        """Process one reading and return a :class:`StepResult`."""
        start = _time.perf_counter()
        if self.raw_t and t <= self.raw_t[-1]:
            raise ValueError("Time stamps must be strictly increasing.")
        if p < 0:
            raise ValueError("Power must be non-negative.")
        self.raw_t.append(float(t))
        self.raw_p.append(float(p))
        if self.next_tick is None:
            self.next_tick = np.ceil(t / self.dt) * self.dt

        new = self._resample()
        events = self._detect()
        running = sorted(self.labeler.running)
        action = None
        if self.controller is not None and self.grid_t:
            action = self.controller.check(self.grid_t[-1], self.energy_j,
                                           running)
            if action is not None:
                self.log.actions.append(action)

        elapsed = (_time.perf_counter() - start) * 1000.0
        self.log.elapsed_ms.append(elapsed)
        return StepResult(time=t, new_samples=new, events=events,
                          energy_j=self.energy_j, running=running,
                          action=action, elapsed_ms=elapsed)

    def _resample(self):
        ticks = []
        latest = self.raw_t[-1]
        while self.next_tick <= latest + 1e-9:
            ticks.append(self.next_tick)
            self.next_tick += self.dt
        if not ticks:
            return []
        if len(self.raw_t) >= 3:
            spline = NaturalCubicSpline(np.array(self.raw_t),
                                        np.array(self.raw_p))
            values = np.clip(spline(np.array(ticks)), 0.0, None)
        else:
            values = np.interp(ticks, self.raw_t, self.raw_p)
        out = []
        for tick, value in zip(ticks, np.atleast_1d(values)):
            if self.grid_p:
                self.energy_j += self.dt * (self.grid_p[-1] + value) / 2.0
            self.grid_t.append(float(tick))
            self.grid_p.append(float(value))
            self.log.grid_time.append(float(tick))
            self.log.grid_power.append(float(value))
            self.log.energy_j.append(self.energy_j)
            out.append((float(tick), float(value)))
        return out

    def _detect(self):
        span = 6 * self.window + 6
        if len(self.grid_t) < 2 * self.window + 1:
            return []
        offset = max(0, len(self.grid_t) - span)
        tail_t = self.grid_t[offset:]
        tail_p = self.grid_p[offset:]
        found = []
        for event in detect_events(tail_t, tail_p, self.threshold,
                                   self.window):
            index = event.index + offset
            if index <= self.last_event_index:
                continue
            # Wait until a full second window has arrived after the step,
            # so a larger step that follows (whose ringing this might be)
            # is already visible to the ringing filter.
            if index + 2 * self.window + 2 > len(self.grid_t) - 1:
                continue
            self.last_event_index = index
            labelled = self.labeler.label(
                type(event)(index, event.time, event.delta))
            found.append(labelled)
            self.log.events.append(labelled)
        return found


def run_closed_loop(simulator, processor):
    """Stream a simulator through ``processor`` and apply OFF commands.

    An OFF command issued while processing the reading at time ``t`` is
    applied to the simulated smart plug immediately, so it shows in the very
    next reading (within one sample period).
    """
    for t, p in simulator.stream():
        result = processor.process(t, p)
        if result.action is not None:
            simulator.switch_off(result.action.appliance, t)
    return processor.log
