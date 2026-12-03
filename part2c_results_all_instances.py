from cfl_data import family
from part2a import evaluate_w
from part2c import subgradient_method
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
            best_w, best_lambda, iterations = subgradient_method(inst, max_iterations, tolerance, step)

            # --------------------------------------
            # 2. LP relaxation of CFL

            cfl_lp = build_cfl(inst, relax=True)
            z_lp_cfl, _, _ = solve(cfl_lp)

            # --------------------------------------
            # 3. LP relaxation of CFL+

            cfl_plus_lp = build_cfl(inst, relax=True, strengthen=True)
            z_lp_cfl_plus, _, _ = solve(cfl_plus_lp)

            # --------------------------------------
            # 4. Integer optimum of CFL

            cfl_ip = build_cfl(inst)
            z_ip, _, time = solve(cfl_ip)
            print(time)
            # --------------------------------------
            # 5. Calculate percentage gaps

            gap_w = calculate_gap(z_ip, best_w)
            gap_cfl = calculate_gap(z_ip, z_lp_cfl)
            gap_cfl_plus = calculate_gap(z_ip, z_lp_cfl_plus)

            # --------------------------------------
            # 6. Save results

            results.append({
                "Family": fam,
                "Seed": seed,
                "Ratio": ratio,
                "Subgradient Bound": best_w,
                "LP Bound (CFL)": z_lp_cfl,
                "LP Bound (CFL+)": z_lp_cfl_plus,
                "Integer Optimum": z_ip,
                "Gap Subgradient (%)": gap_w,
                "Gap CFL (%)": gap_cfl,
                "Gap CFL+ (%)": gap_cfl_plus,
                "Subgradient Iterations": iterations
            })

            print(f"Subgradient bound: {best_w:.4f}")
            print(f"LP bound (CFL): {z_lp_cfl:.4f}")
            print(f"LP bound (CFL+): {z_lp_cfl_plus:.4f}")
            print(f"Integer optimum: {z_ip:.4f}")
            print(f"Subgradient gap: {gap_w:.2f}%")


# --------------------------------------------------
# Create and save results table
# --------------------------------------------------

df = pd.DataFrame(results)

# Save CSV
output_file = "subgradient_comparison.csv"
df.to_csv(output_file, index=False)

# Display results
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n\nFINAL RESULTS")
print(df.to_string(index=False))

print(f"\nResults saved to: {output_file}")