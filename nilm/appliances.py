"""Appliance definitions and the signature library used for identification."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Appliance:
    """An appliance identified by name and steady-state power rating (W)."""

    name: str
    rating: float


#: Nominal steady-state power signatures (W). Values are typical name-plate
#: figures; the least-squares step refines them for each household.
DEFAULT_LIBRARY = (
    Appliance("LED lighting", 60.0),
    Appliance("Television", 100.0),
    Appliance("Refrigerator", 150.0),
    Appliance("Washing machine", 500.0),
    Appliance("Microwave oven", 1200.0),
    Appliance("Electric kettle", 2000.0),
)


def library_by_name(library=DEFAULT_LIBRARY):
    """Return the library as a ``{name: Appliance}`` dictionary."""
    return {appliance.name: appliance for appliance in library}


def nearest_appliance(step_w, candidates):
    """Return the candidate whose rating is closest to ``|step_w|``."""
    if not candidates:
        raise ValueError("No candidate appliances to match against.")
    size = abs(step_w)
    return min(candidates, key=lambda a: abs(a.rating - size))
