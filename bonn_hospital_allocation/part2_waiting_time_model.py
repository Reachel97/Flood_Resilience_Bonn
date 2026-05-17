"""
part2_waiting_time_model.py
---------------------------
Stepwise waiting-time ILP model (Section 4.2 of the report).

The key idea: a hospital can serve more than its baseline capacity, but
each additional "batch" of patients incurs an extra waiting penalty.

Mathematical formulation (matching the report):

    Sets
        B : set of buildings
        H : set of hospitals
        K : set of time steps {1, 2, ..., K}

    Parameters
        d(h, b)  : travel time between hospital h and building b   (minutes)
        c_h      : per-step throughput / individual capacity        (int)
        t_w      : extra waiting time added per step                (minutes)
        w(k) = (k - 1) * t_w   -- waiting cost at step k

    Decision variables
        x_{h,b,k} in {0, 1}   -- 1 iff building b is assigned to
                                  hospital h in step k

    Objective
        minimise   sum_h sum_b sum_k  ( d(h,b) + w(k) ) * x_{h,b,k}

    Constraints
        (1)  sum_b x_{h,b,k} <= c_h            for all h, k       (per-step capacity)
        (2)  sum_h sum_k x_{h,b,k} = 1         for all b          (each building once)

The optional HQ100 flood scenario is modelled by multiplying the travel
time of buildings inside the flood polygon by a stress factor. This
forces those buildings to be assigned to later steps (= longer waiting
times), reproducing the report's finding that flood-affected areas have
higher waiting times.
"""

from __future__ import annotations
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

from part1_basic_model import build_distance_matrix

DATA_DIR = Path(__file__).parent / "data"

# Travel-time conversion: at ~30 km/h urban speed, 1 km ~= 2 minutes.
MIN_PER_KM = 2.0


# --------------------------------------------------------------------------- #
# Flood-zone helper
# --------------------------------------------------------------------------- #
def point_in_polygon(lat: float, lon: float,
                     polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting test. polygon is a list of (lat, lon) vertices."""
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        lat_i, lon_i = polygon[i]
        lat_j, lon_j = polygon[j]
        if ((lon_i > lon) != (lon_j > lon)) and \
           (lat < (lat_j - lat_i) * (lon - lon_i) / (lon_j - lon_i + 1e-12) + lat_i):
            inside = not inside
        j = i
    return inside


def flag_flooded_buildings(buildings: pd.DataFrame,
                           flood_polygon: list[tuple[float, float]]) -> pd.Series:
    """Boolean Series, True for buildings inside the flood polygon."""
    return buildings.apply(
        lambda r: point_in_polygon(r["lat"], r["lon"], flood_polygon),
        axis=1,
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def solve_part2(hospitals: pd.DataFrame,
                buildings: pd.DataFrame,
                K: int = 6,
                t_w: float = 15.0,
                flooded_mask: pd.Series | None = None,
                flood_penalty: float = 2.5,
                verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """
    Solve the stepwise waiting-time ILP.

    Parameters
    ----------
    hospitals
        DataFrame with hospital_id, name, lat, lon, capacity.
    buildings
        DataFrame with building_id, lat, lon.
    K
        Number of time steps. More steps -> more flexibility, more variables.
    t_w
        Waiting time added per step (minutes). The report tested 5, 15, 45.
    flooded_mask
        Optional boolean Series aligned with `buildings`. True entries are
        treated as flood-affected: their travel times are multiplied by
        `flood_penalty` to model damaged road networks (HQ100 scenario).
    flood_penalty
        Multiplier applied to travel times of flooded buildings.
    verbose
        Print solver progress.

    Returns
    -------
    (assignments_df, info_dict)
        assignments_df : one row per building with assigned (h, k) and metrics
        info_dict      : objective value, solve time, scenario summary
    """
    H = hospitals["hospital_id"].tolist()
    B = buildings["building_id"].tolist()
    steps = list(range(1, K + 1))

    # Distance matrix (km) -> travel time (minutes)
    D_km = build_distance_matrix(hospitals, buildings)
    T = D_km * MIN_PER_KM   # travel time matrix, minutes

    # HQ100 stress: damaged roads make flooded buildings slower to reach
    if flooded_mask is not None:
        flood_idx = np.where(flooded_mask.to_numpy())[0]
        T[:, flood_idx] *= flood_penalty

    h_idx = {h: i for i, h in enumerate(H)}
    b_idx = {b: j for j, b in enumerate(B)}
    cap = dict(zip(hospitals["hospital_id"], hospitals["capacity"]))

    # Feasibility check: across K steps, total throughput must cover all B
    total_throughput = K * sum(cap.values())
    if total_throughput < len(B):
        raise ValueError(
            f"Total throughput over {K} steps = {total_throughput} < "
            f"{len(B)} buildings. Increase K or hospital capacities."
        )

    n_vars = len(H) * len(B) * K
    if verbose:
        print(f"Part 2 model: {len(H)} hospitals, {len(B)} buildings, "
              f"K = {K} steps, t_w = {t_w} min")
        print(f"  -> {n_vars:,} binary variables")
        if flooded_mask is not None:
            print(f"  -> HQ100 scenario: {flooded_mask.sum()} buildings flagged "
                  f"as flooded (travel time x{flood_penalty})")

    # ----------------------------- Model ---------------------------------- #
    model = pulp.LpProblem("Part2_WaitingTimeAllocation", pulp.LpMinimize)

    # Decision variables
    x = {(h, b, k): pulp.LpVariable(f"x_{h}_{b}_{k}", cat="Binary")
         for h in H for b in B for k in steps}

    # Objective
    model += pulp.lpSum(
        (T[h_idx[h], b_idx[b]] + (k - 1) * t_w) * x[(h, b, k)]
        for h in H for b in B for k in steps
    ), "TotalCostMinutes"

    # Constraint (1): capacity per step
    for h in H:
        for k in steps:
            model += (
                pulp.lpSum(x[(h, b, k)] for b in B) <= cap[h],
                f"cap_h{h}_k{k}",
            )

    # Constraint (2): each building assigned exactly once
    for b in B:
        model += (
            pulp.lpSum(x[(h, b, k)] for h in H for k in steps) == 1,
            f"assign_{b}",
        )

    # --------------------------- Solve ------------------------------------ #
    t0 = time.time()
    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=300)
    status = model.solve(solver)
    elapsed = time.time() - t0

    if verbose:
        print(f"  Solver status: {pulp.LpStatus[status]}  ({elapsed:.1f}s)")
        print(f"  Objective (total minutes): {pulp.value(model.objective):.2f}")

    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"Solver did not find an optimal solution: "
                           f"{pulp.LpStatus[status]}")

    # --------------------------- Extract ---------------------------------- #
    name_lookup = dict(zip(hospitals["hospital_id"], hospitals["name"]))
    rows = []
    for b in B:
        for h in H:
            for k in steps:
                if x[(h, b, k)].value() > 0.5:
                    travel = T[h_idx[h], b_idx[b]]
                    wait = (k - 1) * t_w
                    rows.append({
                        "building_id": b,
                        "lat": buildings.loc[buildings.building_id == b, "lat"].iloc[0],
                        "lon": buildings.loc[buildings.building_id == b, "lon"].iloc[0],
                        "assigned_hospital_id": h,
                        "assigned_hospital_name": name_lookup[h],
                        "step": k,
                        "travel_time_min": round(float(travel), 2),
                        "waiting_time_min": round(float(wait), 2),
                        "total_cost_min": round(float(travel + wait), 2),
                    })
                    break
            else:
                continue
            break

    df = pd.DataFrame(rows).sort_values("building_id").reset_index(drop=True)

    info = {
        "objective_total_minutes": pulp.value(model.objective),
        "solver_seconds": elapsed,
        "K": K,
        "t_w": t_w,
        "scenario": "HQ100" if flooded_mask is not None else "Standard",
        "n_flooded": int(flooded_mask.sum()) if flooded_mask is not None else 0,
    }
    return df, info


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    hospitals = pd.read_csv(DATA_DIR / "hospitals.csv")
    buildings = pd.read_csv(DATA_DIR / "buildings.csv")
    flood_poly_df = pd.read_csv(DATA_DIR / "flood_zone.csv")
    flood_polygon = list(zip(flood_poly_df["lat"], flood_poly_df["lon"]))

    print("=" * 70)
    print("PART 2 - Stepwise waiting-time ILP")
    print("=" * 70)

    # --- Standard scenario (no flood) ---
    print("\n[Scenario 1] Standard (no flood), t_w = 15 min, K = 6 steps")
    df_std, info_std = solve_part2(hospitals, buildings,
                                   K=6, t_w=15.0)
    df_std.to_csv(DATA_DIR / "assignments_part2_standard.csv", index=False)
    print(f"  Step distribution (number of buildings at each step):")
    print(df_std["step"].value_counts().sort_index().to_string())

    # --- HQ100 scenario (flooded) ---
    print("\n[Scenario 2] HQ100 flood, t_w = 15 min, K = 6 steps")
    flooded_mask = flag_flooded_buildings(buildings, flood_polygon)
    df_hq, info_hq = solve_part2(hospitals, buildings,
                                 K=6, t_w=15.0,
                                 flooded_mask=flooded_mask,
                                 flood_penalty=2.5)
    df_hq.to_csv(DATA_DIR / "assignments_part2_hq100.csv", index=False)
    print(f"  Step distribution (number of buildings at each step):")
    print(df_hq["step"].value_counts().sort_index().to_string())

    # --- Quick comparison ---
    print("\nScenario comparison:")
    print(f"  Standard total cost (min): {info_std['objective_total_minutes']:.1f}")
    print(f"  HQ100    total cost (min): {info_hq['objective_total_minutes']:.1f}")
    delta = info_hq['objective_total_minutes'] - info_std['objective_total_minutes']
    print(f"  Flood-induced extra cost : {delta:.1f}  "
          f"({delta / info_std['objective_total_minutes'] * 100:.1f}% more)")


if __name__ == "__main__":
    main()
