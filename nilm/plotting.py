"""Matplotlib figures for the NILM results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .integration import JOULES_PER_KWH  # noqa: E402

ON_COLOR = "#1a9850"
OFF_COLOR = "#d73027"
PALETTE = ["#4970FF", "#00A3A3", "#712ED5", "#E8871E", "#C0392B",
           "#2E8B57", "#7F8C8D"]


def _finish(fig, ax, path, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_aggregate(time, power, events, path):
    """Aggregate power versus time with detected events marked."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(time / 60.0, power, color="#333333", lw=0.8,
            label="Aggregate power")
    for k, event in enumerate(events):
        color = ON_COLOR if event.delta > 0 else OFF_COLOR
        ax.axvline(event.time / 60.0, color=color, lw=0.9, ls="--",
                   alpha=0.8)
        ax.annotate(event.appliance or event.kind,
                    xy=(event.time / 60.0, ax.get_ylim()[1]),
                    xytext=(2, -4 - 9 * (k % 3)), textcoords="offset points",
                    fontsize=5.5, color=color, va="top")
    ax.plot([], [], color=ON_COLOR, ls="--", label="ON event")
    ax.plot([], [], color=OFF_COLOR, ls="--", label="OFF event")
    ax.legend(loc="center right", fontsize=7)
    return _finish(fig, ax, path, "Aggregate power with detected events",
                   "Time (min)", "Power (W)")


def plot_appliances(result, path):
    """Disaggregated power of each identified appliance versus time."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    t = result.time / 60.0
    layers = [np.full(t.size, result.baseline)]
    labels = [f"Base load ({result.baseline:.0f} W)"]
    for name in result.names:
        layers.append(result.appliance_power[name])
        labels.append(f"{name} ({result.ratings[name]:.0f} W)")
    ax.stackplot(t, layers, labels=labels,
                 colors=["#BBBBBB"] + PALETTE[:len(result.names)],
                 alpha=0.85)
    ax.plot(t, result.power, color="black", lw=0.4, alpha=0.6,
            label="Measured")
    ax.legend(loc="upper left", fontsize=6.5, ncol=2)
    return _finish(fig, ax, path, "Disaggregated appliance power (stacked)",
                   "Time (min)", "Power (W)")


def plot_cumulative_energy(time, energy_j, path, budget_j=None,
                           crossing_time=None, action=None):
    """Cumulative energy versus time with the budget and control action."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(np.asarray(time) / 60.0, np.asarray(energy_j) / JOULES_PER_KWH,
            color=PALETTE[0], lw=1.6, label="Cumulative energy")
    if budget_j is not None:
        ax.axhline(budget_j / JOULES_PER_KWH, color=OFF_COLOR, ls="--",
                   lw=1.0, label=f"Budget {budget_j / JOULES_PER_KWH:.2f} kWh")
    if crossing_time is not None:
        ax.axvline(crossing_time / 60.0, color="#555555", ls=":", lw=1.0,
                   label=f"Budget reached (secant) t = {crossing_time:.1f} s")
    if action is not None:
        ax.annotate(f"OFF: {action.appliance}",
                    xy=(action.time / 60.0, action.energy_j / JOULES_PER_KWH),
                    xytext=(-110, 20), textcoords="offset points",
                    fontsize=8, arrowprops={"arrowstyle": "->"})
    ax.legend(loc="upper left", fontsize=7)
    return _finish(fig, ax, path, "Cumulative energy", "Time (min)",
                   "Energy (kWh)")


def plot_realtime(log, true_time, true_power, path, action=None):
    """Closed-loop run: measured power before/after the OFF command."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    t = np.asarray(log.grid_time) / 60.0
    ax.plot(true_time / 60.0, true_power, color="#BBBBBB", lw=2.2,
            label="Without control")
    ax.plot(t, log.grid_power, color=PALETTE[0], lw=0.8,
            label="Measured with control")
    if action is not None:
        ax.axvline(action.time / 60.0, color=OFF_COLOR, ls="--", lw=1.0,
                   label=f"OFF command: {action.appliance}")
    ax.legend(loc="upper left", fontsize=7)
    return _finish(fig, ax, path, "Real-time control: load shedding",
                   "Time (min)", "Power (W)")


def plot_integration_convergence(rows, path):
    """Log-log error of trapezoid and Simpson rules versus intervals."""
    n = np.array([r[0] for r in rows])
    trap = np.array([r[1] for r in rows])
    simp = np.array([r[2] for r in rows])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.loglog(n, trap, "o-", color=PALETTE[0], label="Trapezoid")
    ax.loglog(n, simp, "s-", color=PALETTE[2], label="Simpson 1/3")
    ax.loglog(n, trap[0] * (n[0] / n) ** 2, ":", color="grey",
              label=r"$O(h^2)$ slope")
    ax.loglog(n, simp[0] * (n[0] / n) ** 4, "--", color="grey",
              label=r"$O(h^4)$ slope")
    ax.legend(fontsize=7)
    return _finish(fig, ax, path, "Integration error convergence",
                   "Number of intervals n", "Absolute error (J)")


def plot_spline_comparison(t_raw, p_raw, grid, spline_vals, linear_vals,
                           path):
    """Spline versus linear resampling around a switching step."""
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(grid, spline_vals, "-", color=PALETTE[0], lw=1.2,
            label="Cubic spline")
    ax.plot(grid, linear_vals, "--", color=PALETTE[3], lw=1.0,
            label="Linear")
    ax.plot(t_raw, p_raw, "ko", ms=3.5, label="Meter readings")
    ax.legend(fontsize=7)
    return _finish(fig, ax, path, "Resampling across a 2 kW step",
                   "Time (s)", "Power (W)")
