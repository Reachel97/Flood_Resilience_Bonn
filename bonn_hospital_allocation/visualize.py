"""
visualize.py
------------
Generate interactive maps and static comparison plots from the model outputs.

Produces:
    outputs/part1_map.html          - Part 1 assignments, coloured by hospital
    outputs/part2_standard_map.html - Part 2 standard scenario, coloured by step
    outputs/part2_hq100_map.html    - Part 2 HQ100 flood scenario
    outputs/comparison_chart.png    - Step distribution & cost bar chart
"""

from __future__ import annotations
from pathlib import Path

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

BONN_CENTER = (50.7374, 7.0982)

# Ten visually distinct colours for the ten hospitals.
HOSPITAL_COLORS = [
    "#e6194B", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#469990", "#9A6324",
]

# Step colour gradient: green -> yellow -> orange -> dark red
STEP_COLORS = {
    1: "#2ecc71",  # green       no wait
    2: "#f1c40f",  # yellow      +15 min
    3: "#e67e22",  # orange      +30 min
    4: "#e74c3c",  # red         +45 min
    5: "#c0392b",  # dark red    +60 min
    6: "#7b241c",  # deeper red  +75 min
}


# --------------------------------------------------------------------------- #
# Folium helpers
# --------------------------------------------------------------------------- #
def _base_map() -> folium.Map:
    m = folium.Map(location=BONN_CENTER, zoom_start=12,
                   tiles="CartoDB positron", control_scale=True)
    return m


def _add_hospital_markers(m: folium.Map, hospitals: pd.DataFrame,
                          color_by_id: dict[int, str] | None = None) -> None:
    for _, h in hospitals.iterrows():
        color = (color_by_id or {}).get(h["hospital_id"], "black")
        folium.Marker(
            location=[h["lat"], h["lon"]],
            popup=folium.Popup(
                f"<b>{h['name']}</b><br>"
                f"ID: {h['hospital_id']}<br>"
                f"Capacity (per step): {h['capacity']}<br>"
                f"Employees: {h['employees']}",
                max_width=260,
            ),
            tooltip=h["name"],
            icon=folium.Icon(color="white", icon_color=color, icon="plus", prefix="fa"),
        ).add_to(m)


def _add_flood_polygon(m: folium.Map) -> None:
    flood_df = pd.read_csv(DATA_DIR / "flood_zone.csv")
    folium.Polygon(
        locations=list(zip(flood_df["lat"], flood_df["lon"])),
        color="#1f77b4", weight=2,
        fill=True, fill_color="#1f77b4", fill_opacity=0.20,
        popup="HQ100 flood zone",
        tooltip="Flood zone (HQ100)",
    ).add_to(m)


def _add_legend(m: folium.Map, items: list[tuple[str, str]], title: str) -> None:
    """Add a fixed-position legend in the bottom-left."""
    rows = "".join(
        f"<div style='margin:2px 0'>"
        f"<span style='display:inline-block;width:14px;height:14px;"
        f"background:{c};border:1px solid #555;margin-right:6px;"
        f"vertical-align:middle'></span>{label}</div>"
        for label, c in items
    )
    html = f"""
    <div style="position: fixed; bottom: 24px; left: 24px; z-index: 9999;
                background: rgba(255,255,255,0.95); padding: 10px 12px;
                border: 1px solid #aaa; border-radius: 6px;
                font: 12px/1.3 sans-serif; box-shadow: 0 2px 6px rgba(0,0,0,0.15);">
        <div style="font-weight:600; margin-bottom: 6px">{title}</div>
        {rows}
    </div>
    """
    m.get_root().html.add_child(folium.Element(html))


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #
def map_part1(hospitals: pd.DataFrame, assignments: pd.DataFrame,
              out_path: Path) -> None:
    """Part 1 map: each building coloured by its assigned hospital."""
    color_by_id = {
        hid: HOSPITAL_COLORS[i % len(HOSPITAL_COLORS)]
        for i, hid in enumerate(hospitals["hospital_id"])
    }
    m = _base_map()

    for _, row in assignments.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=2.5,
            color=color_by_id[row["assigned_hospital_id"]],
            fill=True, fill_opacity=0.85, weight=0,
            popup=f"Building {row['building_id']}<br>"
                  f"-> {row['assigned_hospital_name']}<br>"
                  f"Distance: {row['distance_km']:.2f} km",
        ).add_to(m)

    _add_hospital_markers(m, hospitals, color_by_id)
    legend_items = [
        (f"H{hid} - {hospitals.loc[hospitals.hospital_id==hid,'name'].iloc[0]}",
         color_by_id[hid])
        for hid in hospitals["hospital_id"]
    ]
    _add_legend(m, legend_items, "Assigned hospital")
    m.save(out_path)


def map_part2(hospitals: pd.DataFrame, assignments: pd.DataFrame,
              title: str, out_path: Path, show_flood: bool = False) -> None:
    """Part 2 map: buildings coloured by their step (waiting-time bucket)."""
    m = _base_map()

    for _, row in assignments.iterrows():
        step = int(row["step"])
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=2.5,
            color=STEP_COLORS.get(step, "#000"),
            fill=True, fill_opacity=0.85, weight=0,
            popup=(f"Building {row['building_id']}<br>"
                   f"-> {row['assigned_hospital_name']}<br>"
                   f"Step {step}  (wait: {row['waiting_time_min']:.0f} min)<br>"
                   f"Travel: {row['travel_time_min']:.1f} min<br>"
                   f"Total: {row['total_cost_min']:.1f} min"),
        ).add_to(m)

    _add_hospital_markers(m, hospitals)
    if show_flood:
        _add_flood_polygon(m)

    legend_items = [
        (f"Step {k} (+{(k-1)*15} min wait)", STEP_COLORS[k])
        for k in sorted(STEP_COLORS)
        if k in assignments["step"].unique()
    ]
    _add_legend(m, legend_items, title)
    m.save(out_path)


# --------------------------------------------------------------------------- #
# Static comparison chart
# --------------------------------------------------------------------------- #
def comparison_chart(df_part1: pd.DataFrame,
                     df_std: pd.DataFrame,
                     df_hq: pd.DataFrame,
                     out_path: Path) -> None:
    """Side-by-side comparison of step distributions and per-hospital load."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    # ---- 1. Step distribution: Standard vs HQ100 ---- #
    ax = axes[0]
    steps = sorted(set(df_std["step"]).union(df_hq["step"]))
    std_counts = df_std["step"].value_counts().reindex(steps, fill_value=0)
    hq_counts  = df_hq["step"].value_counts().reindex(steps, fill_value=0)
    x = np.arange(len(steps))
    w = 0.4
    ax.bar(x - w/2, std_counts, w, label="Standard", color="#2ecc71")
    ax.bar(x + w/2, hq_counts,  w, label="HQ100 flood", color="#e74c3c")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Step {s}" for s in steps])
    ax.set_ylabel("Buildings")
    ax.set_title("Part 2: step distribution by scenario")
    ax.legend(frameon=False)

    # ---- 2. Hospital load: Part 1 vs Part 2 standard ---- #
    ax = axes[1]
    p1 = df_part1["assigned_hospital_name"].value_counts()
    p2 = df_std["assigned_hospital_name"].value_counts()
    names = sorted(set(p1.index).union(p2.index),
                   key=lambda n: -p2.get(n, 0))
    p1v = [p1.get(n, 0) for n in names]
    p2v = [p2.get(n, 0) for n in names]
    y = np.arange(len(names))
    ax.barh(y - 0.2, p1v, 0.4, label="Part 1 (uniform cap)", color="#3498db")
    ax.barh(y + 0.2, p2v, 0.4, label="Part 2 (individual cap)", color="#e67e22")
    ax.set_yticks(y)
    ax.set_yticklabels([n[:24] for n in names], fontsize=8)
    ax.set_xlabel("Buildings assigned")
    ax.set_title("Hospital load: Part 1 vs Part 2")
    ax.legend(frameon=False, fontsize=8)
    ax.invert_yaxis()

    # ---- 3. Travel + wait time histograms (Part 2 scenarios) ---- #
    ax = axes[2]
    ax.hist(df_std["total_cost_min"], bins=20, alpha=0.6,
            label="Standard", color="#2ecc71", edgecolor="white")
    ax.hist(df_hq["total_cost_min"], bins=20, alpha=0.6,
            label="HQ100 flood", color="#e74c3c", edgecolor="white")
    ax.set_xlabel("Total cost per building (min)")
    ax.set_ylabel("Buildings")
    ax.set_title("Cost distribution: travel + wait")
    ax.legend(frameon=False)

    fig.suptitle("Bonn hospital allocation - model comparison", fontsize=13, y=1.05)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    hospitals = pd.read_csv(DATA_DIR / "hospitals.csv")
    df_part1 = pd.read_csv(DATA_DIR / "assignments_part1.csv")
    df_std   = pd.read_csv(DATA_DIR / "assignments_part2_standard.csv")
    df_hq    = pd.read_csv(DATA_DIR / "assignments_part2_hq100.csv")

    map_part1(hospitals, df_part1, OUT_DIR / "part1_map.html")
    map_part2(hospitals, df_std,
              "Part 2: Standard (no flood)",
              OUT_DIR / "part2_standard_map.html",
              show_flood=False)
    map_part2(hospitals, df_hq,
              "Part 2: HQ100 flood scenario",
              OUT_DIR / "part2_hq100_map.html",
              show_flood=True)
    comparison_chart(df_part1, df_std, df_hq,
                     OUT_DIR / "comparison_chart.png")

    print("Generated visualisations in", OUT_DIR)
    for f in sorted(OUT_DIR.glob("*")):
        print(" ", f.name)


if __name__ == "__main__":
    main()
