"""Input validation and CSV input/output for smart-meter measurements."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

MIN_SAMPLES = 4
TIME_COLUMN = "time_s"
POWER_COLUMN = "power_w"


class DataValidationError(ValueError):
    """Raised when meter measurements violate the input requirements."""


def validate_measurements(time, power, min_samples=MIN_SAMPLES):
    """Check and convert a series of (time, power) measurements.

    Parameters
    ----------
    time : array_like
        Sample times in seconds. Must be strictly increasing.
    power : array_like
        Aggregate active power in watts. Must be non-negative.
    min_samples : int
        Smallest number of samples accepted.

    Returns
    -------
    tuple of numpy.ndarray
        The validated ``(time, power)`` arrays as ``float64``.

    Raises
    ------
    DataValidationError
        If any requirement is violated.
    """
    t = np.asarray(time, dtype=float)
    p = np.asarray(power, dtype=float)

    if t.ndim != 1 or p.ndim != 1:
        raise DataValidationError("Time and power must be 1-D sequences.")
    if t.shape != p.shape:
        raise DataValidationError(
            f"Time and power lengths differ ({t.size} vs {p.size})."
        )
    if t.size < min_samples:
        raise DataValidationError(
            f"At least {min_samples} samples are required, got {t.size}."
        )
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(p))):
        raise DataValidationError("Time and power must be finite numbers.")

    steps = np.diff(t)
    if np.any(steps <= 0):
        bad = int(np.argmax(steps <= 0)) + 1
        raise DataValidationError(
            f"Time stamps must be strictly increasing "
            f"(sample {bad}: t={t[bad]} after t={t[bad - 1]})."
        )
    if np.any(p < 0):
        bad = int(np.argmax(p < 0))
        raise DataValidationError(
            f"Power must be non-negative (sample {bad}: P={p[bad]} W)."
        )
    return t, p


def load_csv(path):
    """Load and validate a two-column CSV file of time (s) and power (W).

    The file needs a header row containing ``time_s`` and ``power_w``.
    """
    path = Path(path)
    times, powers = [], []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if TIME_COLUMN not in fields or POWER_COLUMN not in fields:
            raise DataValidationError(
                f"CSV header must contain '{TIME_COLUMN}' and "
                f"'{POWER_COLUMN}', found {fields}."
            )
        for line_no, row in enumerate(reader, start=2):
            try:
                times.append(float(row[TIME_COLUMN]))
                powers.append(float(row[POWER_COLUMN]))
            except (TypeError, ValueError) as exc:
                raise DataValidationError(
                    f"Non-numeric value on line {line_no} of {path.name}."
                ) from exc
    return validate_measurements(times, powers)


def save_csv(path, time, power):
    """Write validated measurements to a CSV file with a header row."""
    t, p = validate_measurements(time, power)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([TIME_COLUMN, POWER_COLUMN])
        for ti, pi in zip(t, p):
            writer.writerow([f"{ti:.3f}", f"{pi:.2f}"])
