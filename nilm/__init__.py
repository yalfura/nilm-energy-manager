"""Smart Energy Management System with Real-Time NILM.

Numerical methods used:

* natural cubic spline interpolation (:mod:`nilm.interpolation`)
* finite differences for event detection (:mod:`nilm.events`)
* trapezoidal and Simpson's 1/3 integration (:mod:`nilm.integration`)
* linear least squares via the normal equations (:mod:`nilm.estimation`)
* the secant method (:mod:`nilm.rootfinding`)
"""

from .appliances import DEFAULT_LIBRARY, Appliance
from .controller import BudgetController, ControlAction
from .data import DataValidationError, load_csv, validate_measurements
from .estimation import Disaggregator
from .events import Event, detect_events
from .integration import simpson, trapezoid
from .interpolation import NaturalCubicSpline, resample_uniform
from .realtime import RealTimeNILM, run_closed_loop
from .rootfinding import secant

__all__ = [
    "Appliance", "BudgetController", "ControlAction", "DEFAULT_LIBRARY",
    "DataValidationError", "Disaggregator", "Event", "NaturalCubicSpline",
    "RealTimeNILM", "detect_events", "load_csv", "resample_uniform",
    "run_closed_loop", "secant", "simpson", "trapezoid",
    "validate_measurements",
]

__version__ = "1.0.0"
