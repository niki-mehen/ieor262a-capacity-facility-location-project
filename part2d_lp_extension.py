"""
Repeating part 2(d) with  extension track c
----------------------------------------------

Repeat (c) with the bounds xij ≤ dj removed from the Lagrangian problem. Explain
both values of w* with Part 1(c) and Proposition 4.8.3. (part2d.py)

IN THIS FILE:
Start the method at the optimal dual values of the demand constraints in the LP relaxation of (CFL+), read as
in cfl_model.py, and report what happens.
"""
from cfl_model import *
from part1 import build_cfl_track_c
import numpy as np
import pandas as pd

def dual_unbound_evaluate_w_extension(lam, inst):
    I, J = inst["I"], inst["J"]

    if lam is None:
        lam = {j: 0.0 for j in J}

    w = sum(lam[j] * inst["d"][j] for j in J)

    # Initialize all shipments to zero and all sites closed
    x_sol = {(i, j): 0.0 for i in I for j in J}
    y_sol = {i: 0 for i in I}

    for i in I:
        reduced_costs = {j: inst["c"][i, j] - lam[j] for j in J}
        order = sorted(J, key=lambda j: reduced_costs[j])

        def calculate_open_cost(capacity, fixed_cost):
            remaining = capacity
            reduced_shipping_cost = 0.0
            allocations = {}

            for j in order:
                if reduced_costs[j] >= 0 or remaining <= 0:
                    break

                allocation = remaining
                allocations[j] = allocation
                reduced_shipping_cost += reduced_costs[j] * allocation
                remaining -= allocation

            return fixed_cost + reduced_shipping_cost, allocations

        # Evaluate small and large capacity options
        small_cost, small_allocations = calculate_open_cost(
            inst["q"][i], inst["f"][i]
        )

        large_cost, large_allocations = calculate_open_cost(
            inst["q2"][i], inst["f2"][i]
        )

        # Choose the cheapest option (including closing at cost zero)
        best_cost = min(0, small_cost, large_cost)

        if best_cost < 0:
            w += best_cost

            if best_cost == small_cost:
                y_sol[i] = 1
                allocations = small_allocations
            else:
                y_sol[i] = 2
                allocations = large_allocations

            for j, allocation in allocations.items():
                x_sol[i, j] = allocation

    return float(w), x_sol, y_sol

def dual_unbound_subgradient_method_extension(inst, max_iterations, tolerance, step, lam):
    # Step 1: Initialize problem, and lambda
    
    # Set up instance
    I = inst["I"]
    J = inst["J"]
    D = inst["d"]

    # Define initial values
    best_w = -np.inf
    best_lambda = lam.copy()
    count = 0

    # Step 2: Evaluate w by computing x_t. If g(x_t) <= 0 and (lambda)g(x) = 0, stop
    for t in range(1, max_iterations+1):
        count = count+1
        w, x, y = dual_unbound_evaluate_w_extension(lam, inst)

        if w > best_w:
            best_w = w
            best_lambda = lam.copy()

        # Calculate subgradient, g(x_t)
        g = {j: D[j] - sum(x[i, j] for i in I) for j in J}

        if (all(g[j] <= tolerance for j in g)
            and abs(sum(lam[j] * g[j] for j in g)) <= tolerance):
            break

        # Step 3: set d_t and update lambda. Increment t and return to Step 2.
        g_norm = np.sqrt(sum(g[j]**2 for j in J))
        d_t = {j: g[j]/g_norm for j in g}
        theta = step/t  # Step size method arbitrarily picked

        lam_project = {j: lam[j] + theta * d_t[j] for j in d_t}
        lam = {j: max(lam_project[j], 0) for j in lam_project}  # componentwise projection

    return best_w, best_lambda, count

if __name__ == '__main__':

# solve subgradients
    families = ["S", "L"]
    seeds = [801, 802, 803]
    ratios = [2, 4, 8]

    max_iterations = 5000
    tolerance = 1e-6

    # --------------------------------------------------
    # Helper function: calculate percentage gap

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
        
        # LP relaxation and the duals of the demand constraints (Parts 2 and 3)
                name = f"cfl_{fam}_r{ratio:g}_s{seed}"         # file names in instances/

                lp = build_cfl_track_c(inst, relax=True, strengthen=True)
                z_lp, _, _ = solve(lp, lp_file=name + '_lp.lp')   # write the LP, then solve
                print('LP relaxation value', round(z_lp, 2))
                print('duals of the first five demand rows', 
                    [round(lp.dual[lp.demand[j]], 2) for j in inst['J'][:5]])
                # initialize new lambda
                lam_0 = { j: lp.dual[lp.demand[j]] for j in inst['J']}

                # --------------------------------------
                # 1. Subgradient method: Lagrangian bound
                if fam == "S":
                    step = 100
                if fam == "L":
                    step = 5000
                best_w, best_lambda, iterations = dual_unbound_subgradient_method_extension(
                    inst, max_iterations, tolerance, step, lam = lam_0)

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
                 #   "Gap Subgradient (%)": gap_w,
                    "Subgradient Iterations": iterations
                })

                print(f"Subgradient bound: {best_w:.4f}")
                #print(f"Integer optimum: {z_ip:.4f}")
                #print(f"Subgradient gap: {gap_w:.2f}%")


    # --------------------------------------------------
    # Create and save results table

    df = pd.DataFrame(results)

    # Save CSV
    output_file = "part2d_lp_extension_results.csv"
    df.to_csv(output_file, index=False)

    # Display results
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    print("\n\nFINAL RESULTS")
    print(df.to_string(index=False))

    print(f"\nResults saved to: {output_file}")
