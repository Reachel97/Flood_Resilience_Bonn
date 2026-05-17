"""
generate_data.py
----------------
Generate synthetic Bonn-like data for the hospital-allocation models.

Bonn is centred at roughly 50.7374° N, 7.0982° E. We place ten public
hospitals at approximate real-world coordinates and scatter a configurable
number of "building blocks" around the city, with two extra hot-spots to
mimic dense urban clusters.

Hospital capacities follow the same logic as the report:
    coefficient = total_buildings / total_employees
    capacity_h  = employees_h * coefficient

Two CSVs are written into ./data/:
    - hospitals.csv : id, name, lat, lon, employees, capacity
    - buildings.csv : id, lat, lon

The Rhine flows roughly north–south through Bonn around longitude 7.12 E.
A simple "flood polygon" is also written to data/flood_zone.csv for use
in the HQ100 scenario.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
SEED = 42
RNG = np.random.default_rng(SEED)

BONN_CENTER = (50.7374, 7.0982)
N_BUILDINGS = 500          # demo size — the real project had ~95,000
DATA_DIR = Path(__file__).parent / "data"

# Approximate locations and employee counts for ten public Bonn hospitals.
# Numbers are rough orders of magnitude that preserve the relative
# capacity ranking described in the report (Universitätsklinikum is largest).
HOSPITALS_TEMPLATE = [
    # name,                              lat,     lon,    employees
    ("Universitaetsklinikum Bonn",      50.6957, 7.1027, 8000),
    ("Johanniter Waldkrankenhaus",      50.7350, 7.0860,  800),
    ("Gemeinschaftskrankenhaus Bonn",   50.7390, 7.1140,  700),
    ("Malteser-Krankenhaus Bonn",       50.6610, 7.1500, 1200),
    ("LVR-Klinik Bonn",                 50.6810, 7.1450, 1500),
    ("St. Marien-Hospital",             50.7440, 7.0820,  600),
    ("Evangelisches Klinikum",          50.7180, 7.0680,  900),
    ("DRK-Krankenhaus Bonn",            50.7270, 7.1310,  500),
    ("GFO Kliniken Bonn",               50.7470, 7.0950,  650),
    ("Beethovenklinik",                 50.7320, 7.0950,  312),
]

# Flood zone: a rough polygon following the Rhine through central Bonn.
# Used in the HQ100 scenario to mark inaccessible / flooded buildings.
FLOOD_POLYGON = [
    (50.7600, 7.1180),
    (50.7600, 7.1280),
    (50.7000, 7.1450),
    (50.6500, 7.1500),
    (50.6500, 7.1380),
    (50.7000, 7.1300),
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _scatter(center: tuple[float, float], n: int,
             sd_lat: float, sd_lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample n points from an isotropic Gaussian around `center`."""
    lats = RNG.normal(center[0], sd_lat, n)
    lons = RNG.normal(center[1], sd_lon, n)
    return lats, lons


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
def generate_hospitals() -> pd.DataFrame:
    """Return a DataFrame of hospitals with computed capacities."""
    df = pd.DataFrame(
        HOSPITALS_TEMPLATE,
        columns=["name", "lat", "lon", "employees"],
    )

    # Same logic as the report: coefficient = total_buildings / total_employees.
    # In the original Bonn data the per-step capacity equalled the building
    # count exactly. For the demo we deliberately tighten it to ~70% so the
    # stepwise waiting-time mechanic actually triggers (some buildings get
    # pushed to step 2+), making the Part 2 output visually distinct.
    coefficient = (0.70 * N_BUILDINGS) / df["employees"].sum()
    df["capacity"] = (df["employees"] * coefficient).round().astype(int)

    df.insert(0, "hospital_id", range(1, len(df) + 1))
    return df


def generate_buildings(n: int = N_BUILDINGS) -> pd.DataFrame:
    """Return a DataFrame of building points scattered around Bonn."""
    # 70% main urban cloud, 15% hotspot near city centre, 15% to the south
    n_main, n_hot1, n_hot2 = int(0.70 * n), int(0.15 * n), n - int(0.70 * n) - int(0.15 * n)

    main_lats, main_lons = _scatter(BONN_CENTER,         n_main, 0.025, 0.035)
    hot1_lats, hot1_lons = _scatter((50.7340, 7.0980),   n_hot1, 0.005, 0.008)
    hot2_lats, hot2_lons = _scatter((50.6900, 7.1500),   n_hot2, 0.008, 0.012)

    lats = np.concatenate([main_lats, hot1_lats, hot2_lats])
    lons = np.concatenate([main_lons, hot1_lons, hot2_lons])

    df = pd.DataFrame({
        "building_id": range(1, n + 1),
        "lat": lats,
        "lon": lons,
    })
    return df


def generate_flood_polygon() -> pd.DataFrame:
    """Return the flood polygon vertices for the HQ100 scenario."""
    return pd.DataFrame(FLOOD_POLYGON, columns=["lat", "lon"])


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    hospitals = generate_hospitals()
    buildings = generate_buildings()
    flood = generate_flood_polygon()

    hospitals.to_csv(DATA_DIR / "hospitals.csv", index=False)
    buildings.to_csv(DATA_DIR / "buildings.csv", index=False)
    flood.to_csv(DATA_DIR / "flood_zone.csv", index=False)

    print(f"Wrote {len(hospitals)} hospitals to {DATA_DIR/'hospitals.csv'}")
    print(f"Wrote {len(buildings)} buildings to {DATA_DIR/'buildings.csv'}")
    print(f"Wrote {len(flood)}-vertex flood polygon to {DATA_DIR/'flood_zone.csv'}")
    print("\nHospital capacities:")
    print(hospitals[["hospital_id", "name", "employees", "capacity"]].to_string(index=False))


if __name__ == "__main__":
    main()
