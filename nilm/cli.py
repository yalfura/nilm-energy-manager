"""Command-line interface: ``python -m nilm {sample,csv,stream}``."""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np

from .appliances import library_by_name
from .controller import BudgetController
from .data import DataValidationError, load_csv
from .integration import JOULES_PER_KWH, energy_cost, kwh_to_joules
from .pipeline import DEFAULT_PRIORITY, analyse
from .realtime import RealTimeNILM, run_closed_loop
from .simulation import default_household

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / \
    "sample_household.csv"


def build_parser():
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m nilm",
        description="Smart energy management with real-time NILM.")
    parser.add_argument("source", choices=["sample", "csv", "stream"],
                        help="built-in sample data, a CSV file, or a "
                             "simulated live meter stream")
    parser.add_argument("path", nargs="?", help="CSV file (source=csv)")
    parser.add_argument("--dt", type=float, default=1.0,
                        help="resampling step in seconds (default 1)")
    parser.add_argument("--threshold", type=float, default=50.0,
                        help="event threshold in watts (default 50)")
    parser.add_argument("--tariff", type=float, default=50.0,
                        help="electricity price per kWh (default 50)")
    parser.add_argument("--currency", default="Rs",
                        help="currency label for costs (default Rs)")
    parser.add_argument("--budget-kwh", type=float, default=0.40,
                        help="energy budget in kWh (default 0.40)")
    parser.add_argument("--priority", default=",".join(DEFAULT_PRIORITY),
                        help="comma-separated sheddable appliances, lowest "
                             "priority first")
    parser.add_argument("--at", type=float, action="append", default=[],
                        metavar="T", help="report interpolated power at "
                                          "time T seconds (repeatable)")
    parser.add_argument("--plots", default="figures",
                        help="folder for figures (default: figures)")
    parser.add_argument("--no-plots", action="store_true",
                        help="skip figure generation")
    return parser


def _priority(text):
    names = [n.strip() for n in text.split(",") if n.strip()]
    known = library_by_name()
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"Unknown appliance(s) in priority list: {unknown}")
    return names


def run_offline(args, time, power, out=None):
    """Analyse recorded data and print the results."""
    budget_j = kwh_to_joules(args.budget_kwh)
    result = analyse(time, power, dt=args.dt, threshold=args.threshold,
                     budget_j=budget_j, priority=_priority(args.priority))
    nilm = result.nilm
    cur = args.currency

    def say(text=""):
        print(text, file=out or sys.stdout)

    say(f"Samples: {time.size}  span: {time[0]:.1f}-{time[-1]:.1f} s  "
        f"resampled to {result.grid.size} points (dt = {args.dt} s)")
    for t_query in args.at:
        say(f"Interpolated power at t = {t_query:.2f} s: "
            f"{result.spline(t_query):.2f} W")

    say(f"\nDetected events ({len(nilm.events)}):")
    say(f"  {'time (s)':>9}  {'type':<4} {'step (W)':>9}  appliance")
    for e in nilm.events:
        say(f"  {e.time:9.1f}  {e.kind:<4} {e.delta:9.1f}  {e.appliance}")

    energies = nilm.energy_by_appliance("simpson")
    total = sum(energies.values())
    nominal = library_by_name()
    say("\nAppliance ratings and energy (Simpson's rule):")
    say(f"  {'appliance':<16}{'nominal':>9}{'estimated':>11}"
        f"{'kWh':>9}{'share':>8}{'cost':>10}")
    for name, e_j in energies.items():
        est = nilm.baseline if name == "Base load" else nilm.ratings[name]
        nom = f"{nominal[name].rating:.0f}" if name in nominal else "-"
        say(f"  {name:<16}{nom:>9}{est:>11.1f}"
            f"{e_j / JOULES_PER_KWH:>9.4f}{100 * e_j / total:>7.1f}%"
            f"{energy_cost(e_j, args.tariff):>10.2f}")
    say(f"  residual RMS of least-squares fit: {nilm.residual_rms:.2f} W")

    say("\nTotal energy:")
    say(f"  trapezoid : {result.energy_trapezoid:12.1f} J "
        f"({result.energy_trapezoid / JOULES_PER_KWH:.4f} kWh)")
    say(f"  Simpson   : {result.energy_simpson:12.1f} J "
        f"({result.energy_simpson / JOULES_PER_KWH:.4f} kWh)")
    say(f"  difference: {result.rule_difference_pct:.5f} %")
    say(f"  cost      : {cur} "
        f"{energy_cost(result.energy_simpson, args.tariff):.2f} "
        f"at {cur} {args.tariff:.2f}/kWh")

    b = result.budget
    say(f"\nEnergy budget {args.budget_kwh:.3f} kWh:")
    if b.reached:
        say(f"  reached at t = {b.crossing_time:.2f} s "
            f"(secant, {b.secant_iterations} iterations)")
        say(f"  running then: {', '.join(b.running)}")
        if b.action:
            say(f"  control action: switch OFF '{b.action.appliance}' "
                f"(lowest-priority running appliance)")
        else:
            say("  no sheddable appliance was running")
    elif b.crossing_time is not None:
        say(f"  not reached yet; forecast t = {b.crossing_time:.1f} s "
            f"(least-squares trend + secant)")
    else:
        say("  not reached and no crossing forecast (power not rising)")

    if not args.no_plots:
        _offline_plots(result, Path(args.plots))
        say(f"\nFigures written to {args.plots}/")
    return result


def _offline_plots(result, folder):
    from . import plotting

    nilm = result.nilm
    b = result.budget
    plotting.plot_aggregate(nilm.time, nilm.power, nilm.events,
                            folder / "aggregate_power_events.png")
    plotting.plot_appliances(nilm, folder / "appliance_power.png")
    plotting.plot_cumulative_energy(
        result.grid, result.cumulative, folder / "cumulative_energy.png",
        budget_j=b.budget_j if b else None,
        crossing_time=b.crossing_time if b and b.reached else None,
        action=b.action if b else None)


def run_stream(args, out=None):
    """Run the closed-loop real-time simulation."""
    sim = default_household()
    controller = BudgetController(kwh_to_joules(args.budget_kwh),
                                  _priority(args.priority))
    processor = RealTimeNILM(dt=args.dt, threshold=args.threshold,
                             controller=controller)

    def say(text=""):
        print(text, file=out or sys.stdout)

    say("Streaming simulated meter readings (1 per second)...")
    log = run_closed_loop(sim, processor)
    for e in log.events:
        say(f"  t = {e.time:7.1f} s  {e.kind:<3} {e.delta:8.1f} W  "
            f"-> {e.appliance}")
    for a in log.actions:
        say(f"  t = {a.time:7.1f} s  BUDGET REACHED "
            f"({a.energy_j / JOULES_PER_KWH:.4f} kWh) -> OFF '{a.appliance}'")
    ms = log.elapsed_ms
    say(f"Per-sample processing: mean {statistics.mean(ms):.3f} ms, "
        f"max {max(ms):.3f} ms over {len(ms)} samples")
    final = log.energy_j[-1]
    say(f"Energy used: {final / JOULES_PER_KWH:.4f} kWh, cost "
        f"{args.currency} {energy_cost(final, args.tariff):.2f}")

    if not args.no_plots:
        from . import plotting

        folder = Path(args.plots)
        reference = default_household()
        t_ref = reference.sample_times()
        plotting.plot_realtime(log, t_ref, reference.true_power(t_ref),
                               folder / "realtime_control.png",
                               log.actions[0] if log.actions else None)
        plotting.plot_cumulative_energy(
            log.grid_time, log.energy_j, folder / "realtime_energy.png",
            budget_j=controller.budget_j,
            action=log.actions[0] if log.actions else None)
        say(f"Figures written to {args.plots}/")
    return log


def main(argv=None):
    """Entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.source == "stream":
            run_stream(args)
            return 0
        path = SAMPLE_CSV if args.source == "sample" else args.path
        if path is None:
            raise ValueError("A CSV path is required when source is 'csv'.")
        time, power = load_csv(path)
        run_offline(args, np.asarray(time), np.asarray(power))
        return 0
    except (DataValidationError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
