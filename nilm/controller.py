"""Energy-budget controller that sheds the lowest-priority load."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ControlAction:
    """An OFF command issued by the controller."""

    time: float
    appliance: str
    energy_j: float
    reason: str = "energy budget reached"


class BudgetController:
    """Issues one OFF command when cumulative energy reaches the budget.

    Parameters
    ----------
    budget_j : float
        Energy budget in joules.
    priority : list of str
        Sheddable appliances ordered from *lowest* to highest priority.
        Appliances not in the list (e.g. the refrigerator) are protected and
        are never switched off.
    """

    def __init__(self, budget_j, priority):
        if budget_j <= 0:
            raise ValueError("Budget must be positive.")
        self.budget_j = float(budget_j)
        self.priority = list(priority)
        self.action = None

    def choose(self, running):
        """Lowest-priority appliance among ``running``, or ``None``."""
        for name in self.priority:
            if name in running:
                return name
        return None

    def check(self, time, energy_j, running):
        """Return a :class:`ControlAction` the first time the budget is hit."""
        if self.action is not None or energy_j < self.budget_j:
            return None
        target = self.choose(running)
        if target is None:
            return None
        self.action = ControlAction(time=time, appliance=target,
                                    energy_j=energy_j)
        return self.action
