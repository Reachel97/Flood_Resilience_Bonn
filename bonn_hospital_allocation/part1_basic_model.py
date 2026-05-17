"""
part1_basic_model.py
--------------------
Basic ILP location-allocation model (Section 4.1 of the report).

Mathematical formulation (exactly as in the report):

    Sets
        B : set of buildings
        H : set of hospitals

    Parameters
        d(h, b)  : distance between hospital h and building b      [non-negative]
        capacity : uniform capacity for every hospital              [int]
        d_max    : maximum allowed travel distance                  [optional]

    Decision variables
        x_h     in {0, 1}    -- 1 iff hospital h is selected (open)
        y_{h,b} in {0, 1}    -- 1 iff building b is assigned to hospital h

    Objective
        minimise  sum_{h in H} sum_{b in B}  d(h, b) * y_{h,b}

    Constraints
        (1)  y_{h,b} <= x_h                       for all h, b
        (2)  sum_h y_{h,b} = 1                    for all b
        (3)  sum_b y_{h,b} <= capacity            for all h
        (4)  d(h, b) > d_max => y_{h,b} = 0       for all h, b   (optional)

This is integer linear programming (ILP): binary decision variables,
linear objective, linear constraints.
"""

from __future__ import annotations
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

DATA_DIR = Path(__file__).parent / "data"


# --------------------------------------------------------------------------- #
# Distance computation
# --------------------------------------------------------------------------- #
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points, in km."""
    r = 6371.0  # Earth radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_distance_matrix(hospitals: pd.DataFrame,
                          buildings: pd.DataFrame) -> np.ndarray:
    """Return |H| x |B| matrix of haversine distances in km."""
    n_h, n_b = len(hospitals), len(buildings)
    D = np.empty((n_h, n_b))
    h_lat = hospitals["lat"].to_numpy()
    h_lon = hospitals["lon"].to_numpy()
    b_lat = buildings["lat"].to_numpy()
    b_lon = buildings["lon"].to_numpy()
    for i in range(n_h):
        for j in range(n_b):
            D[i, j] = haversine_km(h_lat[i], h_lon[i], b_lat[j], b_lon[j])
    return D


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def solve_part1(hospitals: pd.DataFrame,
                buildings: pd.DataFrame,
                uniform_capacity: int | None = None,
                d_max: float | None = None,
                verbose: bool = True) -> pd.DataFrame:
    """
    Solve the basic location-allocation ILP.

    Parameters
    ----------
    hospitals
        DataFrame with columns hospital_id, name, lat, lon, capacity.
    buildings
        DataFrame with columns building_id, lat, lon.
    uniform_capacity
        If given, overrides per-hospital capacities with this single value
        (this is what the report calls the "uniform capacity" assumption).
        If None, falls back to each hospital's individual capacity column.
    d_max
        If given, drops any (h, b) pair with d(h, b) > d_max (km).
    verbose
        Print solver progress and summary.

    Returns
    -------
    DataFrame with one row per building: building_id, lat, lon,
    assigned_hospital_id, assigned_hospital_name, distance_km.
    """
    H = hospitals["hospital_id"].tolist()
    B = buildings["building_id"].tolist()

    D = build_distance_matrix(hospitals, buildings)
    h_idx = {h: i for i, h in enumerate(H)}
    b_idx = {b: j for j, b in enumerate(B)}

    # Capacity
    if uniform_capacity is None:
        cap = dict(zip(hospitals["hospital_id"], hospitals["capacity"]))
    else:
        cap = {h: uniform_capacity for h in H}

    if sum(cap.values()) < len(B):
        raise ValueError(
            f"Total hospital capacity ({sum(cap.values())}) is less than "
            f"the number of buildings ({len(B)}). Problem is infeasible."
        )

    if verbose:
        print(f"Part 1 model: {len(H)} hospitals, {len(B)} buildings")
        print(f"  -> {len(H) * len(B):,} y-variables (binary)")
        print(f"  -> {len(H):,} x-variables (binary)")

    # ----------------------------- Model ---------------------------------- #
    model = pulp.LpProblem("Part1_BasicAllocation", pulp.LpMinimize)

    # Decision variables
    x = {h: pulp.LpVariable(f"x_{h}", cat="Binary") for h in H}
    y = {}
    for h in H:
        for b in B:
            # Constraint (4): forbid pairs that exceed d_max by simply not
            # creating the variable. This is more efficient than adding a
            # constraint y = 0 for every violating pair.
            if d_max is not None and D[h_idx[h], b_idx[b]] > d_max:
                continue
            y[(h, b)] = pulp.LpVariable(f"y_{h}_{b}", cat="Binary")

    # Objective: minimise total assignment distance
    model += pulp.lpSum(
        D[h_idx[h], b_idx[b]] * y[(h, b)] for (h, b) in y
    ), "TotalDistance"

    # Constraint (1): y_{h,b} <= x_h
    for (h, b), var in y.items():
        model += var <= x[h], f"link_{h}_{b}"

    # Constraint (2): every building assigned to exactly one hospital
    for b in B:
        pairs = [y[(h, b)] for h in H if (h, b) in y]
        if not pairs:
            raise ValueError(
                f"Building {b} has no feasible hospital within d_max={d_max} km."
            )
        model += pulp.lpSum(pairs) == 1, f"assign_{b}"

    # Constraint (3): hospital capacity
    for h in H:
        pairs = [y[(h, b)] for b in B if (h, b) in y]
        if pairs:
            model += pulp.lpSum(pairs) <= cap[h], f"cap_{h}"

    # --------------------------- Solve ------------------------------------ #
    t0 = time.time()
    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=120)
    status = model.solve(solver)
    elapsed = time.time() - t0

    if verbose:
        print(f"  Solver status: {pulp.LpStatus[status]}  ({elapsed:.1f}s)")
        print(f"  Objective (total distance, km): {pulp.value(model.objective):.2f}")

    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"Solver did not find an optimal solution: "
                           f"{pulp.LpStatus[status]}")

    # --------------------------- Extract ---------------------------------- #
    rows = []
    name_lookup = dict(zip(hospitals["hospital_id"], hospitals["name"]))
    for b in B:
        for h in H:
            if (h, b) in y and y[(h, b)].value() > 0.5:
                rows.append({
                    "building_id": b,
                    "lat": buildings.loc[buildings.building_id == b, "lat"].iloc[0],
                    "lon": buildings.loc[buildings.building_id == b, "lon"].iloc[0],
                    "assigned_hospital_id": h,
                    "assigned_hospital_name": name_lookup[h],
                    "distance_km": D[h_idx[h], b_idx[b]],
                })
                break
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    hospitals = pd.read_csv(DATA_DIR / "hospitals.csv")
    buildings = pd.read_csv(DATA_DIR / "buildings.csv")

    print("=" * 70)
    print("PART 1 - Basic ILP (uniform capacity, simple distance minimisation)")
    print("=" * 70)

    # In the report's Part 1, all hospitals share one capacity. We mirror that:
    # uniform_capacity = total_buildings / n_hospitals (rounded up so feasible).
    uniform = math.ceil(len(buildings) / len(hospitals))
    assignments = solve_part1(
        hospitals, buildings,
        uniform_capacity=uniform,
        d_max=None,
    )

    out = DATA_DIR / "assignments_part1.csv"
    assignments.to_csv(out, index=False)
    print(f"\nWrote {len(assignments)} assignments to {out}")

    summary = (assignments
               .groupby("assigned_hospital_name")
               .agg(buildings=("building_id", "count"),
                    avg_distance_km=("distance_km", "mean"))
               .round(2)
               .sort_values("buildings", ascending=False))
    print("\nPer-hospital summary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
