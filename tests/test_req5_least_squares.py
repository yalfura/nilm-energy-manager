"""Requirement 5: least-squares ratings within 2 % of 150, 100, 2000 W."""

import numpy as np
import pytest

from nilm.estimation import Disaggregator, gaussian_elimination, \
    least_squares
from nilm.simulation import default_household, three_appliance_test_signal

TRUE_RATINGS = {"Refrigerator": 150.0, "Television": 100.0,
                "Electric kettle": 2000.0}


@pytest.mark.parametrize("seed", range(5))
def test_ratings_within_two_percent(seed):
    t, p, _, _ = three_appliance_test_signal(seed=seed, noise_std=5.0)
    result = Disaggregator().fit(t, p)
    assert set(result.ratings) == set(TRUE_RATINGS)
    for name, true in TRUE_RATINGS.items():
        assert abs(result.ratings[name] - true) / true < 0.02


def test_every_event_assigned_to_correct_appliance():
    t, p, true_times, sim = three_appliance_test_signal(seed=4)
    truth = {}
    for load in sim.loads:
        for start, end in load.intervals:
            truth[start] = truth[end] = load.appliance.name
    result = Disaggregator().fit(t, p)
    for event, true_time in zip(result.events, true_times):
        assert event.appliance == truth[true_time]


def test_household_ratings_corrected_from_library():
    sim = default_household(seed=11)
    t, p = sim.sample()
    result = Disaggregator().fit(t, p)
    for load in sim.loads:
        rating = load.appliance.rating
        assert result.ratings[load.appliance.name] == pytest.approx(
            rating, rel=0.02)
    assert result.baseline == pytest.approx(sim.base_load, abs=2.0)


def test_gaussian_elimination_needs_pivoting():
    a = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    b = np.array([5.0, 3.0, 6.0])
    np.testing.assert_allclose(gaussian_elimination(a, b),
                               np.linalg.solve(a, b))


def test_least_squares_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 4))
    b = rng.normal(size=50)
    np.testing.assert_allclose(least_squares(a, b),
                               np.linalg.lstsq(a, b, rcond=None)[0])
