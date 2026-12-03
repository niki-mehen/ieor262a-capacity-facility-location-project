"""
IN THIS FILE and part2d.py:
Repeat (c) with the bounds xij ≤ dj removed from the Lagrangian problem. Explain
both values of w* with Part 1(c) and Proposition 4.8.3. 

In part2d_lp.py:
Then start the method at the optimal dual values of the demand constraints in the LP relaxation of (CFL+), read as
in cfl_model.py, and report what happens.
"""

from cfl_data import family
from part2d import unbound_evaluate_w, unbound_subgradient_method
from part1 import build_cfl, solve

import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# Experiment settings
# --------------------------------------------------

families = ["S", "L"]
seeds = [801, 802, 803]
ratios = [2, 4, 8]

max_iterations = 5000
tolerance = 1e-6

# --------------------------------------------------
# Helper function: calculate percentage gap
# --------------------------------------------------

def calculate_gap(ip_optimum, lower_bound):
    if ip_optimum == 0:
        return np.nan

    return (ip_optimum - lower_bound) / abs(ip_optimum) * 100

# --------------------------------------------------
# Run experiments
# --------------------------------------------------

results = []

for fam in families:
    for seed in seeds:
        for ratio in ratios:

            print(
                f"\nRunning Family {fam}, "
                f"Seed {seed}, Ratio {ratio}"
            )

            # Generate instance
            inst = family(fam, seed=seed, ratio=ratio)

            # --------------------------------------
            # 1. Subgradient method: Lagrangian bound
            if fam == "S":
                step = 100
            if fam == "L":
                step = 5000
            best_w, best_lambda, iterations = unbound_subgradient_method(inst, max_iterations, tolerance, step)


            # --------------------------------------
            # 5. Calculate percentage gaps

            #gap_w = calculate_gap(z_ip, best_w)
            # --------------------------------------
            # 6. Save results

            results.append({
                "Family": fam,
                "Seed": seed,
                "Ratio": ratio,
                "Subgradient Bound": best_w,
            #   "Integer Optimum": z_ip,
            #    "Gap Subgradient (%)": gap_w,
                "Subgradient Iterations": iterations
            })

            print(f"Subgradient bound: {best_w:.4f}")
          #  print(f"Integer optimum: {z_ip:.4f}")
          #  print(f"Subgradient gap: {gap_w:.2f}%")


# --------------------------------------------------
# Create and save results table
# --------------------------------------------------

df = pd.DataFrame(results)

# Save CSV
output_file = "part2d_results.csv"
df.to_csv(output_file, index=False)

# Display results
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n\nFINAL RESULTS")
print(df.to_string(index=False))

print(f"\nResults saved to: {output_file}")
