"""Reproduce every number and figure used in the project report.

Run from the repository root:  python -m scripts.evaluate
Results are printed and saved to figures/results.json.
"""

import json
import statistics
from pathlib import Path

import numpy as np

from nilm import plotting
from nilm.controller import BudgetController
from nilm.data import load_csv
from nilm.estimation import Disaggregator
from nilm.events import detect_events
from nilm.integration import (JOULES_PER_KWH, integrate_function,
                              kwh_to_joules, simpson)
from nilm.interpolation import NaturalCubicSpline, resample_uniform
from nilm.pipeline import DEFAULT_PRIORITY, analyse
from nilm.realtime import RealTimeNILM, run_closed_loop
from nilm.rootfinding import secant
from nilm.simulation import default_household, three_appliance_test_signal

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
TRIALS = 200


def detection_trials(noise_std, trials=TRIALS):
    """Fraction of trials with exactly the 6 true events within 1 s."""
    ok, worst = 0, 0.0
    for seed in range(trials):
        t, p, truth, _ = three_appliance_test_signal(seed, noise_std)
        events = detect_events(t, p)
        if len(events) == 6:
            err = np.max(np.abs(np.array([e.time for e in events]) - truth))
            worst = max(worst, err)
            ok += err <= 1.0
    return ok / trials, worst


def rating_trials(trials=TRIALS):
    """Worst relative rating error over many noisy test signals."""
    truth = {"Refrigerator": 150.0, "Television": 100.0,
             "Electric kettle": 2000.0}
    worst = {name: 0.0 for name in truth}
    for seed in range(trials):
        t, p, _, _ = three_appliance_test_signal(seed)
        ratings = Disaggregator().fit(t, p).ratings
        for name, value in truth.items():
            worst[name] = max(worst[name], abs(ratings[name] - value) / value)
    return worst


def resampling_study(trials=TRIALS):
    """Spline versus linear resampling on jittered household data."""
    out = {}
    variants = {"spline_no_filter": ("spline", None),
                "spline": ("spline", 10.0),
                "linear": ("linear", 10.0)}
    for label, (method, ratio) in variants.items():
        correct, false_events, rms, energy_err = 0, 0, [], []
        for seed in range(trials):
            sim = default_household(seed=seed, jitter=0.2)
            t, p = sim.sample()
            grid, values = resample_uniform(t, p, method=method)
            result = Disaggregator(ringing_ratio=ratio).fit(grid, values)
            false_events += max(0, len(result.events) - 14)
            correct += len(result.events) == 14
            rms.append(result.residual_rms)
            fine = np.arange(0, 3600.0 + 1e-9, 0.1)
            true_e = simpson(sim.true_power(fine), 0.1)
            energy_err.append(abs(simpson(values, 1.0) - true_e) / true_e)
        out[label] = {"all_14_events": correct / trials,
                      "false_events": false_events,
                      "residual_rms_w": statistics.mean(rms),
                      "energy_error_pct": 100 * statistics.mean(energy_err)}
    return out


def main():
    FIG.mkdir(exist_ok=True)
    results = {}

    # Requirement 3 and noise sensitivity.
    results["detection"] = {}
    for noise in (5, 10, 15, 20, 25):
        rate, worst = detection_trials(noise)
        results["detection"][noise] = {"success": rate, "max_err_s": worst}

    # Requirement 5.
    results["ratings_worst_rel_err"] = rating_trials()

    # Requirement 4: integration accuracy and convergence.
    exact = 500 * np.pi + 600
    trap = integrate_function(lambda x: 500 + 300 * np.sin(x), 0, np.pi,
                              100, "trapezoid")
    simp = integrate_function(lambda x: 500 + 300 * np.sin(x), 0, np.pi,
                              100, "simpson")
    results["integration"] = {"exact": exact, "trapezoid": trap,
                              "simpson": simp,
                              "trap_err_pct": 100 * (trap - exact) / exact,
                              "simp_err_pct": 100 * (simp - exact) / exact}
    rows = []
    for n in (4, 8, 16, 32, 64, 128, 256):
        rows.append((n,
                     abs(integrate_function(lambda x: 500 + 300 * np.sin(x),
                                            0, np.pi, n, "trapezoid")
                         - exact),
                     abs(integrate_function(lambda x: 500 + 300 * np.sin(x),
                                            0, np.pi, n, "simpson")
                         - exact)))
    results["convergence"] = rows
    plotting.plot_integration_convergence(rows, FIG / "convergence.png")

    # Requirement 6.
    sec = secant(lambda t: integrate_function(lambda x: 200 + 50 * x, 0, t,
                                              100) - 5000, 0.0, 20.0)
    results["secant"] = {"root": sec.root, "iterations": sec.iterations,
                         "exact": -4 + np.sqrt(216),
                         "history": sec.history}

    # Spline vs linear resampling.
    results["resampling"] = resampling_study()
    sim = default_household(seed=7, jitter=0.2)
    t, p = sim.sample()
    mask = (t > 2393) & (t < 2408)
    grid = np.linspace(t[mask][0], t[mask][-1], 400)
    spline = NaturalCubicSpline(t, p)
    plotting.plot_spline_comparison(t[mask], p[mask], grid, spline(grid),
                                    np.interp(grid, t, p),
                                    FIG / "spline_vs_linear.png")

    # Offline analysis of the sample CSV (figures for the report).
    t_csv, p_csv = load_csv(ROOT / "data" / "sample_household.csv")
    analysis = analyse(t_csv, p_csv, budget_j=kwh_to_joules(0.40))
    nilm = analysis.nilm
    plotting.plot_aggregate(nilm.time, nilm.power, nilm.events,
                            FIG / "aggregate_power_events.png")
    plotting.plot_appliances(nilm, FIG / "appliance_power.png")
    plotting.plot_cumulative_energy(
        analysis.grid, analysis.cumulative, FIG / "cumulative_energy.png",
        budget_j=analysis.budget.budget_j,
        crossing_time=analysis.budget.crossing_time,
        action=analysis.budget.action)
    true_ratings = {ld.appliance.name: ld.appliance.rating
                    for ld in sim.loads}
    results["offline"] = {
        "events": len(nilm.events),
        "ratings": nilm.ratings, "true_ratings": true_ratings,
        "baseline": nilm.baseline, "residual_rms": nilm.residual_rms,
        "trapezoid_j": analysis.energy_trapezoid,
        "simpson_j": analysis.energy_simpson,
        "rule_diff_pct": analysis.rule_difference_pct,
        "crossing_time": analysis.budget.crossing_time,
        "secant_iterations": analysis.budget.secant_iterations,
        "action": analysis.budget.action.appliance,
        "energy_by_appliance_kwh": {
            k: v / JOULES_PER_KWH
            for k, v in nilm.energy_by_appliance().items()},
    }

    # Closed-loop real-time run.
    live = default_household(seed=7)
    controller = BudgetController(kwh_to_joules(0.40), DEFAULT_PRIORITY)
    log = run_closed_loop(live, RealTimeNILM(controller=controller))
    ref = default_household(seed=7)
    t_ref = ref.sample_times()
    plotting.plot_realtime(log, t_ref, ref.true_power(t_ref),
                           FIG / "realtime_control.png", log.actions[0])
    k = int(np.searchsorted(log.grid_time, log.actions[0].time))
    gp = np.array(log.grid_power)
    without = simpson(ref.true_power(t_ref), 1.0)
    results["realtime"] = {
        "action_time": log.actions[0].time,
        "appliance": log.actions[0].appliance,
        "drop_w": float(gp[k - 9:k + 1].mean() - gp[k + 1:k + 11].mean()),
        "mean_ms": statistics.mean(log.elapsed_ms),
        "p99_ms": float(np.percentile(log.elapsed_ms, 99)),
        "max_ms": max(log.elapsed_ms),
        "energy_with_kwh": log.energy_j[-1] / JOULES_PER_KWH,
        "energy_without_kwh": without / JOULES_PER_KWH,
        "events": len(log.events),
    }

    (FIG / "results.json").write_text(json.dumps(results, indent=2,
                                                 default=float))
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
