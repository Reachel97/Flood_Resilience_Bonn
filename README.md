# Bonn Hospital Allocation - Disaster-Resilient Routing with Integer Linear Programming
<img width="1434" height="768" alt="Screenshot 2026-05-28 144415" src="https://github.com/user-attachments/assets/f55a82e0-2454-4926-a8bc-3a7058902ac7" />



A Python reimplementation of an MSc team project that solved the **hospital location-allocation problem** for the city of Bonn under flood scenarios, using **integer linear programming (ILP)**. The original project was written in Java + Gurobi for the report *"Resilience of Transportation Systems in Disaster Situations: Critical Infrastructure"* by Aibek Zurbayev, Gizem Nermin Sen and Reachel Sabir (Bonn, March 2023).

This repo packages the same mathematical models in **Python + PuLP** (free, open-source) and renders the results as interactive Leaflet maps.

---

## What it does

Given a set of buildings (population) and a set of hospitals (each with a capacity and a location), the model decides **which building should go to which hospital** so that overall travel time + waiting time is minimised, subject to capacity constraints.

Two models are implemented, mirroring the two phases of the original project:

| | **Part 1 - Basic model** | **Part 2 - Waiting-time model** |
|---|---|---|
| **Objective** | Minimise total travel distance | Minimise travel time + step-wise waiting time |
| **Capacities** | Uniform for every hospital | Individual per hospital (∝ employees) |
| **Decision var** | `y[h, b] ∈ {0,1}` | `x[h, b, k] ∈ {0,1}` (adds time step `k`) |
| **Realism** | Quick, simple baseline | Allows over-capacity hospitals with a waiting penalty |

A **HQ100 flood scenario** is also implemented: buildings inside a flood polygon along the Rhine have their travel times multiplied by a stress factor (modelling damaged road networks), and the model re-optimises around the disruption.

---

## Mathematical formulation

### Part 1 - basic ILP

$$
\min \sum_{h \in H} \sum_{b \in B} d(h, b)\, y_{h,b}
$$

subject to

$$
\sum_h y_{h,b} = 1 \quad \forall b, \qquad
\sum_b y_{h,b} \le \text{cap} \quad \forall h, \qquad
y_{h,b} \le x_h, \qquad
y_{h,b}, x_h \in \{0,1\}
$$

### Part 2 - stepwise waiting time

$$
\min \sum_{h \in H} \sum_{b \in B} \sum_{k=1}^{K} \big(d(h, b) + (k-1)\, t_w\big)\, x_{h,b,k}
$$

subject to

$$
\sum_b x_{h,b,k} \le c_h \quad \forall h, k, \qquad
\sum_h \sum_k x_{h,b,k} = 1 \quad \forall b, \qquad
x_{h,b,k} \in \{0,1\}
$$

Each step `k` adds `t_w` minutes of waiting time. Hospitals can serve `c_h` buildings per step, so going beyond the baseline capacity is allowed but penalised by the cumulative waiting time.

---

## Repository layout

```
bonn_hospital_allocation/
├── generate_data.py            # Synthetic Bonn-like hospitals + buildings
├── part1_basic_model.py        # Section 4.1: basic ILP
├── part2_waiting_time_model.py # Section 4.2: stepwise waiting-time ILP
├── visualize.py                # Interactive folium maps + comparison chart
├── main.py                     # End-to-end pipeline (run this)
├── requirements.txt
├── data/                       # Generated CSVs (hospitals, buildings, flood zone)
└── outputs/                    # Generated HTML maps + PNG chart
```

---

## Quick start

```bash
# 1. Install dependencies (PuLP ships with its own free CBC solver)
pip install -r requirements.txt

# 2. Run the full pipeline (data → ILP → maps), takes < 10 seconds
python main.py

# 3. Open any of the generated maps in your browser
xdg-open outputs/part2_standard_map.html   # or just double-click
```

The script runs in under 10 seconds on a laptop for the demo size (500 buildings × 10 hospitals × 6 steps = 30,000 binary variables).

---

## Outputs

After running `main.py` you get:

| File | What it shows |
|---|---|
| `outputs/part1_map.html` | Each building coloured by the hospital it's assigned to (Part 1) |
| `outputs/part2_standard_map.html` | Buildings coloured by waiting-time step, no flood |
| `outputs/part2_hq100_map.html` | Same as above, with the HQ100 flood polygon overlaid |
| `outputs/comparison_chart.png` | Step distribution, hospital load, cost histogram |

Each HTML map is fully interactive - click a building marker to see its assignment, click a hospital pin for its capacity and employee count.

---

## Synthetic data note

The original project used real OpenStreetMap data: ~95,000 building blocks and 10 public hospitals in Bonn, plus a QGIS-generated distance matrix. To keep this repo lightweight and portable, the demo generates **500 synthetic buildings** scattered around realistic Bonn hospital coordinates (Universitätsklinikum, LVR-Klinik, Johanniter Waldkrankenhaus, etc.). The capacity logic and hospital ranking match the report.

To run on real data, replace `data/hospitals.csv` and `data/buildings.csv` with your own files (same column structure) and skip the data-generation step.

---

## Tech stack

- **Python 3.10+**
- **PuLP** - modelling layer for the ILPs (ships with the open-source CBC solver)
- **pandas / NumPy** - data handling
- **Folium** - interactive Leaflet maps
- **Matplotlib** - static comparison chart

No proprietary solvers required.

---

## Background

The project addresses the UN Sustainable Development Goals on resilient cities (1.5, 9.1, 13.1). Bonn lies on the Rhine and was directly affected by the **2021 Western European Flood Event** that caused widespread casualties and damage. Effective disaster management depends on being able to re-route the population to functioning healthcare facilities under partially-disrupted infrastructure - exactly the location-allocation problem this code solves.

For full context, methodology, results across the three waiting-time intervals (5 / 15 / 45 minutes) and the original Bonn maps, see the project report.

---

## Original authors

Aibek Zurbayev, Gizem Nermin Sen, Reachel Sabir (University of Bonn / ICWG, March 2023)

Supervisors: M.Sc. Peter Rottmann, Prof. Dr.-Ing. Jan-Henrik Haunert
