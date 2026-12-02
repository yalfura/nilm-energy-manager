"""Generate data/sample_household.csv from the simulated household.

Timestamps carry +/-0.2 s jitter, as real smart meters rarely report on an
exact grid; this is why the program resamples with a cubic spline.
"""

from pathlib import Path

from nilm.data import save_csv
from nilm.simulation import default_household

OUT = Path(__file__).resolve().parent.parent / "data" / "sample_household.csv"


def main():
    sim = default_household(seed=7, jitter=0.2)
    t, p = sim.sample()
    save_csv(OUT, t, p)
    print(f"Wrote {t.size} samples to {OUT}")


if __name__ == "__main__":
    main()
