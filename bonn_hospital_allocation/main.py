"""
main.py
-------
Run the full Bonn hospital-allocation pipeline end-to-end:
    1. Generate synthetic Bonn data
    2. Solve Part 1 ILP (basic location-allocation)
    3. Solve Part 2 ILP (stepwise waiting-time, both scenarios)
    4. Render interactive maps + comparison chart

Usage:
    python main.py
"""

from __future__ import annotations
import time
from pathlib import Path

import generate_data
import part1_basic_model
import part2_waiting_time_model
import visualize


def banner(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main() -> None:
    t0 = time.time()

    banner("STEP 1/4  Generate synthetic Bonn data")
    generate_data.main()

    banner("STEP 2/4  Solve Part 1 (basic ILP)")
    part1_basic_model.main()

    banner("STEP 3/4  Solve Part 2 (stepwise waiting-time ILP, 2 scenarios)")
    part2_waiting_time_model.main()

    banner("STEP 4/4  Render interactive maps and comparison chart")
    visualize.main()

    banner(f"DONE in {time.time() - t0:.1f}s")
    print("\nOpen any .html file in ./outputs/ in your browser to explore the maps.")


if __name__ == "__main__":
    main()
