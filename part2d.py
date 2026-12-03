"""
IN THIS FILE and part2d_results.py:
Repeat (c) with the bounds xij ≤ dj removed from the Lagrangian problem. Explain
both values of w* with Part 1(c) and Proposition 4.8.3. 

In part2d_lp.py:
Then start the method at the optimal dual values of the demand constraints in the LP relaxation of (CFL+), read as
in cfl_model.py, and report what happens.

"""

from cfl_data import family
import numpy as np

# Remove the xij ≤ dj bound from evaluating w (allocation = min(inst["d"][j], remaining))

def unbound_evaluate_w(lam, inst):
    I, J = inst["I"], inst["J"]

    if lam is None:
        lam = {j: 0.0 for j in J}

    w = sum(lam[j] * inst["d"][j] for j in J) # Lagrangian onstant term lambda^T d

    #iniate all shipments to be zero and all sites closed
    x_sol = {(i, j): 0.0 for i in I for j in J}
    y_sol = {i: 0 for i in I}

    for i in I:
        reduced_costs = {j: inst["c"][i, j] - lam[j] for j in J}
        order = sorted(J, key=lambda j: reduced_costs[j])

        # Calculate optimal shipments given site i is opened
        remaining = inst["q"][i]
        reduced_shipping_cost = 0.0
        allocations = {}

        for j in order:
            if reduced_costs[j] >= 0 or remaining <= 0:
                break

            allocation = remaining # THIS IS THE REMOVED BOUND, FROM min(inst["d"][j], remaining)

            allocations[j] = allocation
            reduced_shipping_cost += reduced_costs[j] * allocation
            remaining -= allocation

        # Compare opening with closing (cost 0)
        open_cost = inst["f"][i] + reduced_shipping_cost

        if open_cost < 0:
            w += open_cost
            y_sol[i] = 1
            for j, allocation in allocations.items():
                x_sol[i, j] = allocation

    return float(w), x_sol, y_sol


def unbound_subgradient_method(inst, max_iterations, tolerance, step):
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
        w, x, y = unbound_evaluate_w(lam, inst)

        if w > best_w:
            best_w = w
            best_lambda = lam.copy()

        # Calculate subgradient, g(x_t)
        g = {j: D[j] - sum(x[i, j] for i in I) for j in J}

        if (all(g[j] <= tolerance for j in g)
            and abs(sum(lam[j] * g[j] for j in g)) <= tolerance):
            break

        # Step 3: set d_t and update lambda. Increment t and return to Step 2.
        g_norm = np.sqrt(sum({j: g[j]**2 for j in g}))
        d_t = {j: g[j]/g_norm for j in g}
        theta = step/t  # Step size method arbitrarily picked

        lam_project = {j: lam[j] + theta * d_t[j] for j in d_t}
        lam = {j: max(lam_project[j], 0) for j in lam_project}  # componentwise projection

    return best_w, best_lambda, count


if __name__ == '__main__':
    
    inst_S = family("S", seed=801, ratio=4)

    best_w_S, best_lambda_S, count_S = unbound_subgradient_method(inst_S, max_iterations=5000, tolerance=1e-6, step=100)
    print("w(lambda) result for 2c, Family S:", best_w_S)
    print("# Iterations, Family S:", count_S)


    inst_L = family("L", seed=801, ratio=2)

    best_w_L, best_lambda_L, count_L = unbound_subgradient_method(inst_L, max_iterations=1000, tolerance=1e-6, step=5000)
    print("w(lambda) result for 2c, Family L:", best_w_L)
    print("# Iterations, Family L:", count_L)