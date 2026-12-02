# Smart Energy Management System with Real-Time NILM

![tests](https://github.com/Yousef-Alfuraij/nilm-energy-manager/actions/workflows/tests.yml/badge.svg)

A Python program that reads the **total** power drawn by a home from a smart
meter, uses **Non-Intrusive Load Monitoring (NILM)** to work out which
appliances are running, reports the energy and cost of each one, and
switches off the lowest-priority appliance when an energy budget is reached.

Every numerical method is implemented from scratch on top of NumPy:

| Method | Where | Used for |
|---|---|---|
| Natural cubic spline (Thomas algorithm) | `nilm/interpolation.py` | Resampling irregular readings; power at any time; smooth `E(t)` |
| Finite differences | `nilm/events.py` | `dP/dt` and switching-event detection |
| Trapezoidal and Simpson's 1/3 rules | `nilm/integration.py` | Total and per-appliance energy |
| Linear least squares (normal equations, Gaussian elimination) | `nilm/estimation.py` | Appliance power ratings |
| Secant method | `nilm/rootfinding.py` | Time at which the energy budget is reached |

## Installation

```bash
git clone https://github.com/Yousef-Alfuraij/nilm-energy-manager.git
cd nilm-energy-manager
python -m pip install -r requirements.txt
```

Python 3.10 or newer is required.

## Usage

```bash
# Built-in one-hour household recording (data/sample_household.csv)
python -m nilm sample --at 1000 --at 2450.5

# Your own CSV file with header: time_s,power_w
python -m nilm csv path/to/readings.csv --tariff 45 --budget-kwh 0.3

# Live simulation: readings arrive one per second, the controller acts
python -m nilm stream --budget-kwh 0.40
```

Options:

| Option | Meaning | Default |
|---|---|---|
| `--at T` | print the interpolated power at time `T` s (repeatable) | – |
| `--tariff` | electricity price per kWh | 50 |
| `--currency` | currency label | Rs |
| `--budget-kwh` | energy budget | 0.40 |
| `--priority` | sheddable appliances, lowest priority first | kettle, washing machine, TV, microwave, lighting |
| `--threshold` | event threshold (W) | 50 |
| `--plots DIR` / `--no-plots` | where to save figures | `figures/` |

Appliances missing from `--priority` (by default the refrigerator) are
protected and are never switched off.

Example output (`python -m nilm sample`, abridged):

```
Detected events (14):
   time (s)  type  step (W)  appliance
      150.5  ON        58.5  LED lighting
      ...
     2400.5  ON      1976.7  Electric kettle
Energy budget 0.400 kWh:
  reached at t = 2433.58 s (secant, 4 iterations)
  control action: switch OFF 'Electric kettle'
```

## Requirements and tests

| # | Requirement (from the proposal) | Test file |
|---|---|---|
| 1 | Reject non-increasing times or negative power | `tests/test_req1_validation.py` |
| 2 | Spline matches measured data within 0.001 W | `tests/test_req2_spline.py` |
| 3 | Detect all 6 test-signal events within ±1 s | `tests/test_req3_events.py` |
| 4 | Both rules within 1 % of 2170.80 J for `P = 500 + 300 sin t` | `tests/test_req4_integration.py` |
| 5 | Least-squares ratings within 2 % of 150, 100, 2000 W | `tests/test_req5_least_squares.py` |
| 6 | Secant time within 0.01 s of 10.697 s | `tests/test_req6_secant.py` |
| 7 | All requirements verified with pytest via GitHub Actions | `tests/test_req7_ci.py`, `.github/workflows/tests.yml` |
| – | Goals: load shedding, < 100 ms per sample, plots, CLI | `tests/test_control_realtime.py` |

```bash
pytest -v                 # 62 tests
flake8 nilm tests scripts # PEP 8 check (also run in CI)
```

GitHub Actions runs the linter and the full test suite on Python 3.10, 3.11
and 3.12 for every push and pull request to `main`.

## Reproducing the report figures

```bash
python -m scripts.make_sample_data   # regenerates data/sample_household.csv
python -m scripts.evaluate           # Monte-Carlo checks + all figures
```

`scripts/evaluate.py` writes every figure and `figures/results.json`.

## Project layout

```
nilm/
  data.py           input validation, CSV I/O
  interpolation.py  natural cubic spline, Thomas solver, resampling
  events.py         finite differences, event detection, ringing filter
  integration.py    trapezoid, Simpson 1/3 (+3/8 for odd n), kWh and cost
  estimation.py     event labelling, Gaussian elimination, least squares
  rootfinding.py    secant method, budget crossing and forecast
  controller.py     budget controller (load shedding)
  realtime.py       sample-by-sample processor and closed loop
  simulation.py     synthetic household and smart-plug simulator
  pipeline.py       offline analysis
  plotting.py       figures
  cli.py            command-line interface
tests/              pytest suite (one file per requirement)
scripts/            sample-data generator and evaluation script
data/               sample_household.csv
```

## Acknowledgements and collaboration

Methods follow Burden & Faires, *Numerical Analysis*, and the NILM approach
follows Hart (1992). Portions of the code, tests and documentation were
drafted with the help of an AI assistant (Claude, Anthropic) and then
reviewed, run and verified by the author. See the project report for the
full list of sources.

## License

## License

MIT – see [LICENSE](LICENSE).
