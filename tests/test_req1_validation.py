"""Requirement 1: reject non-increasing times or negative power."""

import numpy as np
import pytest

from nilm.data import DataValidationError, load_csv, save_csv, \
    validate_measurements
from nilm.realtime import RealTimeNILM

GOOD_T = np.arange(25.0)
GOOD_P = np.full(25, 100.0)


def test_valid_data_is_accepted():
    t, p = validate_measurements(GOOD_T, GOOD_P)
    assert t.dtype == float and p.size == 25


@pytest.mark.parametrize("bad_t", [
    [0, 1, 2, 2, 4],          # repeated time stamp
    [0, 1, 3, 2, 4],          # time goes backwards
    [5, 4, 3, 2, 1],          # fully decreasing
])
def test_non_increasing_time_is_rejected(bad_t):
    with pytest.raises(DataValidationError, match="strictly increasing"):
        validate_measurements(bad_t, [10, 10, 10, 10, 10])


def test_negative_power_is_rejected():
    p = GOOD_P.copy()
    p[7] = -0.1
    with pytest.raises(DataValidationError, match="non-negative"):
        validate_measurements(GOOD_T, p)


@pytest.mark.parametrize("t, p", [
    ([0, 1, 2], [1, 2, 3]),                    # too few samples
    ([0, 1, 2, 3], [1, 2, 3]),                 # length mismatch
    ([0, 1, np.nan, 3], [1, 2, 3, 4]),         # NaN time
    ([0, 1, 2, 3], [1, np.inf, 3, 4]),         # infinite power
])
def test_malformed_input_is_rejected(t, p):
    with pytest.raises(DataValidationError):
        validate_measurements(t, p)


def test_csv_round_trip_and_rejection(tmp_path):
    good = tmp_path / "good.csv"
    save_csv(good, GOOD_T, GOOD_P)
    t, p = load_csv(good)
    np.testing.assert_allclose(p, GOOD_P)

    bad = tmp_path / "bad.csv"
    bad.write_text("time_s,power_w\n0,10\n1,10\n1,10\n2,10\n3,10\n")
    with pytest.raises(DataValidationError):
        load_csv(bad)

    negative = tmp_path / "negative.csv"
    negative.write_text("time_s,power_w\n0,10\n1,-5\n2,10\n3,10\n")
    with pytest.raises(DataValidationError):
        load_csv(negative)


def test_realtime_stream_rejects_bad_samples():
    processor = RealTimeNILM()
    processor.process(0.0, 100.0)
    with pytest.raises(ValueError):
        processor.process(0.0, 100.0)
    with pytest.raises(ValueError):
        processor.process(1.0, -1.0)
