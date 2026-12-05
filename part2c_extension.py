""""
Redo parts 2(a) and 2(c) with the extension track (c) from part 1.

"""

from cfl_data import family
from part1 import build_cfl_track_c, solve

import numpy as np
import pandas as pd
from pathlib import Path


#---------------------------------------------------------
# LAGRANGIAN WITH EXTENSION

def evaluate_w_extension(lam, inst):
    I, J = inst["I"], inst["J"]

    if lam is None:
        lam = {j: 0.0 for j in J}

    w = sum(lam[j] * inst["d"][j] for j in J) # Lagrangian onstant term lambda^T d

    #iniate all shipments to be zero and all sites closed
    x_sol = {(i, j): 0.0 for i in I for j in J}
    s_sol = {i: 0 for i in I}
    l_sol = {i: 0 for i in I}

    for i in I:
        reduced_costs = {j: inst["c"][i, j] - lam[j] for j in J}
        order = sorted(J, key=lambda j: reduced_costs[j])

        def evaluate_facility(capacity, fixed_cost):
            remaining = capacity
            reduced_shipping_cost = 0.0
            allocations = {}

            for j in order:
                if reduced_costs[j] >= 0 or remaining <= 0:
                    break

                allocation = min(inst["d"][j], remaining)
                allocations[j] = allocation
                reduced_shipping_cost += reduced_costs[j] * allocation
                remaining -= allocation

            return fixed_cost + reduced_shipping_cost, allocations

        # Evaluate small and large facility options
        small_cost, small_allocations = evaluate_facility(inst["q"][i], inst["f"][i])
        large_cost, large_allocations = evaluate_facility(inst["q2"][i], inst["f2"][i] )

        # Choose the least-cost option: closed, small, or large
        if small_cost < 0 and small_cost <= large_cost:
            w += small_cost
            s_sol[i] = 1
            for j, allocation in small_allocations.items():
                x_sol[i, j] = allocation

        elif large_cost < 0:
            w += large_cost
            l_sol[i] = 1
            for j, allocation in large_allocations.items():
                x_sol[i, j] = allocation

    return float(w), x_sol, s_sol, l_sol

#---------------------------------------------------------
# SUBGRADIENT WITH EXTENSION
def subgradient_method_extension(inst, max_iterations, tolerance, step):
    # Step 1: Initialize problem, and lambda
    
    # Set up instance
    I = inst["I"]
    J = inst["J"]
    D = inst["d"]

    # Define initial values
    best_w = -np.inf
    lam = {j: 0.0 for j in J}
    best_lambda = lam.copy()
    count = 0

    # Step 2: Evaluate w by computing x_t. If g(x_t) <= 0 and (lambda)g(x) = 0, stop
    for t in range(1, max_iterations+1):
        count = count+1
        w, x, s, l = evaluate_w_extension(lam, inst)

        if w > best_w:
            best_w = w
            best_lambda = lam.copy()

        # Calculate subgradient, g(x_t)
        g = {j: D[j] - sum(x[i, j] for i in I) for j in J}

        if (all(g[j] <= tolerance for j in g)
            and abs(sum(lam[j] * g[j] for j in g)) <= tolerance):
            break

        # Step 3: set d_t and update lambda. Increment t and return to Step 2.
        g_norm = np.sqrt(sum(g[j]**2 for j in g))
        d_t = {j: g[j]/g_norm for j in g}
        theta = step/t  # Step size method arbitrarily picked

        lam_project = {j: lam[j] + theta * d_t[j] for j in d_t}
        lam = {j: max(lam_project[j], 0) for j in lam_project}  # componentwise projection

    return best_w, best_lambda, count



#---------------------------------------------------------
# PRODUCE RESULTS WITH EXTENSION

# Initialize Experiments

families = ["L"]#["S", "L"]
seeds = [802,803]#[801, 802, 803]
ratios = [2, 4, 8]

max_iterations = 5000
tolerance = 1e-6

# Calculate percentage gap
def calculate_gap(ip_optimum, lower_bound):
    if ip_optimum == 0:
        return np.nan

    return (ip_optimum - lower_bound) / abs(ip_optimum) * 100


# --------------------------------------------------
# Run experiments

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
            print('inst')
            # --------------------------------------
            # 1. Subgradient method: Lagrangian bound
            if fam == "S":
                step = 100
                print('step=100')
            if fam == "L":
                step = 5000
                print('step=5000')
            best_w, best_lambda, iterations = subgradient_method_extension(inst, max_iterations, tolerance, step)
            print("subgradient ")
            # --------------------------------------
            # 2. LP relaxation of CFL

            cfl_lp = build_cfl_track_c(inst, relax=True)
            z_lp_cfl, _, _ = solve(cfl_lp)
            print("lp")
            # --------------------------------------
            # 3. LP relaxation of CFL+

            cfl_plus_lp = build_cfl_track_c(inst, relax=True, strengthen=True)
            z_lp_cfl_plus, _, _ = solve(cfl_plus_lp)
            print("lp+")
            # --------------------------------------
            # 4. Integer optimum of CFL

            cfl_ip = build_cfl_track_c(inst)
            z_ip, _, time = solve(cfl_ip)
            z_ip, nodes, solve_time = solve(cfl_ip)
            print("ip")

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


# Create and save results table

df = pd.DataFrame(results)

# Save CSV
output_file = "part2c_extension_results_3.csv"
df.to_csv(output_file, index=False)

# Display results
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n\nFINAL RESULTS")
print(df.to_string(index=False))

print(f"\nResults saved to: {output_file}")