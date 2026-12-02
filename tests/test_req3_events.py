"""Requirement 3: detect all 6 test-signal events within +/-1 s."""

import numpy as np
import pytest

from nilm.events import Event, derivative, detect_events, suppress_ringing
from nilm.interpolation import resample_uniform
from nilm.simulation import default_household, three_appliance_test_signal

THRESHOLD_W = 50.0
TOLERANCE_S = 1.0


@pytest.mark.parametrize("seed", range(10))
def test_all_six_events_found_without_false_events(seed):
    t, p, true_times, _ = three_appliance_test_signal(seed=seed,
                                                      noise_std=5.0)
    events = detect_events(t, p, threshold=THRESHOLD_W)
    assert len(events) == 6, "false or missing events"
    found = np.array([e.time for e in events])
    assert np.max(np.abs(found - true_times)) <= TOLERANCE_S


def test_event_signs_match_on_off():
    t, p, _, _ = three_appliance_test_signal(seed=3)
    kinds = [e.kind for e in detect_events(t, p)]
    assert kinds == ["ON", "ON", "ON", "OFF", "OFF", "OFF"]


def test_single_sample_spike_is_not_an_event():
    t = np.arange(100.0)
    p = np.full(100, 200.0)
    p[50] = 900.0
    assert detect_events(t, p) == []


def test_split_step_is_detected_once():
    t = np.arange(40.0)
    p = np.full(40, 100.0)
    p[20] = 130.0                  # 60 W step split 30 W + 30 W
    p[21:] = 160.0
    events = detect_events(t, p)
    assert len(events) == 1 and events[0].delta == pytest.approx(60.0)


def test_ringing_next_to_large_step_is_suppressed():
    events = [Event(10, 10.5, 2000.0), Event(12, 12.5, -60.0),
              Event(40, 40.5, -60.0)]
    kept = suppress_ringing(events, window=3)
    assert [e.index for e in kept] == [10, 40]


def test_jittered_household_after_spline_resampling():
    sim = default_household(seed=7, jitter=0.2)
    grid, values = resample_uniform(*sim.sample())
    assert len(detect_events(grid, values)) == 14


def test_central_difference_is_exact_for_quadratics():
    x = np.linspace(0, 5, 51)
    d = derivative(x ** 2, dx=0.1)
    np.testing.assert_allclose(d[1:-1], 2 * x[1:-1], atol=1e-9)
