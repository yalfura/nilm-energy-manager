"""Synthetic household load and a simulated smart meter / smart plugs."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .appliances import Appliance


@dataclass
class ScheduledLoad:
    """An appliance with its true rating and on/off schedule (s)."""

    appliance: Appliance
    intervals: list

    def is_on(self, t):
        """On/off state at times ``t`` (on for ``start <= t < end``)."""
        t = np.asarray(t, dtype=float)
        state = np.zeros(t.shape, dtype=bool)
        for start, end in self.intervals:
            state |= (t >= start) & (t < end)
        return state


@dataclass
class HouseholdSimulator:
    """Generates aggregate meter readings and obeys OFF commands.

    ``switch_off`` models a smart plug: once an appliance is switched off it
    stays off for the rest of the simulation.
    """

    loads: list
    duration: float = 3600.0
    dt: float = 1.0
    base_load: float = 80.0
    noise_std: float = 5.0
    jitter: float = 0.0
    seed: int = 0
    _off_since: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    def switch_off(self, name, at_time):
        """Switch ``name`` off from ``at_time`` onwards."""
        if name not in {load.appliance.name for load in self.loads}:
            raise KeyError(f"Unknown appliance '{name}'.")
        self._off_since.setdefault(name, at_time)

    def appliance_power(self, t):
        """True per-appliance power at times ``t`` as ``{name: array}``."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = {}
        for load in self.loads:
            on = load.is_on(t)
            off_from = self._off_since.get(load.appliance.name)
            if off_from is not None:
                on &= t <= off_from
            out[load.appliance.name] = on * load.appliance.rating
        return out

    def true_power(self, t):
        """Noise-free aggregate power at times ``t``."""
        parts = self.appliance_power(t)
        total = self.base_load + sum(parts.values())
        return np.asarray(total, dtype=float)

    def sample_times(self):
        """Nominal sample times, optionally with timing jitter."""
        t = np.arange(0.0, self.duration + 1e-9, self.dt)
        if self.jitter > 0:
            noise = self._rng.uniform(-self.jitter, self.jitter, t.size)
            noise[0] = 0.0
            t = t + noise
        return t

    def measure(self, t):
        """Noisy meter reading(s) at times ``t``."""
        clean = self.true_power(t)
        noise = self._rng.normal(0.0, self.noise_std, np.shape(clean))
        return np.clip(clean + noise, 0.0, None)

    def sample(self):
        """Return the full noisy series ``(time, power)``."""
        t = self.sample_times()
        return t, self.measure(t)

    def stream(self):
        """Yield ``(time, power)`` one reading at a time like a live meter.

        Readings are generated lazily, so an OFF command issued while
        streaming affects every later reading.
        """
        for t in self.sample_times():
            yield float(t), float(self.measure(t)[0])


def default_household(seed=7, noise_std=5.0, jitter=0.0, duration=3600.0):
    """One-hour household scenario used for the sample data and demo.

    True ratings differ slightly from the library values so that the
    least-squares estimation has something to correct.
    """
    loads = [
        ScheduledLoad(Appliance("LED lighting", 63.0), [(150, 3300)]),
        ScheduledLoad(Appliance("Refrigerator", 142.0),
                      [(300, 1200), (2100, 3000)]),
        ScheduledLoad(Appliance("Television", 96.0), [(600, 2700)]),
        ScheduledLoad(Appliance("Washing machine", 480.0), [(900, 2040)]),
        ScheduledLoad(Appliance("Microwave oven", 1150.0), [(1500, 1620)]),
        ScheduledLoad(Appliance("Electric kettle", 1950.0), [(2400, 2580)]),
    ]
    return HouseholdSimulator(loads, duration=duration, noise_std=noise_std,
                              jitter=jitter, seed=seed)


def three_appliance_test_signal(seed=0, noise_std=5.0, base_load=50.0):
    """Synthetic signal with 6 known events (3 appliances, on and off).

    Switching times are deliberately not on the 1 s sampling grid. A 50 W
    standby load is included: with a 0 W floor the meter would clip
    negative noise, which biases the least-squares baseline upwards.
    Returns ``(time, power, true_event_times, simulator)``.
    """
    loads = [
        ScheduledLoad(Appliance("Refrigerator", 150.0), [(100.4, 400.7)]),
        ScheduledLoad(Appliance("Television", 100.0), [(200.2, 500.5)]),
        ScheduledLoad(Appliance("Electric kettle", 2000.0), [(300.6, 350.9)]),
    ]
    sim = HouseholdSimulator(loads, duration=600.0, base_load=base_load,
                             noise_std=noise_std, seed=seed)
    t, p = sim.sample()
    events = sorted(v for load in loads for pair in load.intervals
                    for v in pair)
    return t, p, np.array(events), sim
