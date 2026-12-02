"""Project goals: load shedding, real-time speed, plots and CLI."""

from pathlib import Path

import numpy as np
import pytest

from nilm.cli import main
from nilm.controller import BudgetController
from nilm.estimation import Disaggregator
from nilm.integration import kwh_to_joules
from nilm.pipeline import DEFAULT_PRIORITY
from nilm.plotting import (plot_aggregate, plot_appliances,
                           plot_cumulative_energy)
from nilm.realtime import RealTimeNILM, run_closed_loop
from nilm.simulation import default_household

BUDGET_J = kwh_to_joules(0.40)


@pytest.fixture(scope="module")
def closed_loop():
    sim = default_household(seed=7)
    controller = BudgetController(BUDGET_J, DEFAULT_PRIORITY)
    log = run_closed_loop(sim, RealTimeNILM(controller=controller))
    return sim, log


def test_lowest_priority_running_appliance_is_switched_off(closed_loop):
    _, log = closed_loop
    assert len(log.actions) == 1
    action = log.actions[0]
    # Kettle, TV, refrigerator and lighting are on; kettle is lowest.
    assert action.appliance == "Electric kettle"
    # Command issued at the first sample where energy >= budget.
    energy = np.array(log.energy_j)
    first = int(np.argmax(energy >= BUDGET_J))
    assert action.time == pytest.approx(log.grid_time[first])


def test_power_drops_by_rating_within_one_sample(closed_loop):
    sim, log = closed_loop
    t = np.array(log.grid_time)
    p = np.array(log.grid_power)
    k = int(np.searchsorted(t, log.actions[0].time))
    before = p[k - 9:k + 1].mean()
    after = p[k + 1:k + 11].mean()      # first sample after the command
    assert abs((before - after) - 1950.0) / 1950.0 < 0.02


def test_realtime_processing_under_100_ms(closed_loop):
    _, log = closed_loop
    assert max(log.elapsed_ms) < 100.0


def test_realtime_matches_offline_events(closed_loop):
    sim = default_household(seed=7)
    t, p = sim.sample()
    offline = Disaggregator().fit(t, p)
    _, log = closed_loop
    online_before_action = [e for e in log.events if e.time < 2430]
    offline_before = [e for e in offline.events if e.time < 2430]
    assert [e.appliance for e in online_before_action] == \
        [e.appliance for e in offline_before]


def test_protected_appliance_is_never_shed():
    controller = BudgetController(100.0, ["Television"])
    assert controller.check(5.0, 200.0, ["Refrigerator"]) is None
    action = controller.check(6.0, 210.0, ["Refrigerator", "Television"])
    assert action.appliance == "Television"


def test_three_labelled_plots_are_written(tmp_path):
    sim = default_household(seed=3, duration=900)
    t, p = sim.sample()
    result = Disaggregator().fit(t, p)
    paths = [
        plot_aggregate(t, p, result.events, tmp_path / "a.png"),
        plot_appliances(result, tmp_path / "b.png"),
        plot_cumulative_energy(t, np.cumsum(p), tmp_path / "c.png",
                               budget_j=1e5),
    ]
    for path in paths:
        assert Path(path).stat().st_size > 10_000


@pytest.mark.parametrize("source", ["sample", "stream"])
def test_cli_runs(source, tmp_path, capsys):
    code = main([source, "--at", "1000", "--plots", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Electric kettle" in out
    assert len(list(tmp_path.glob("*.png"))) >= 2


def test_cli_reports_bad_file(capsys):
    assert main(["csv", "does_not_exist.csv"]) == 1
