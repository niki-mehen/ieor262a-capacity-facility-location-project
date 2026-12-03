"""
Part 2c: Implement the subgradient method of Section 4.9.2 with a step size rule of 
your choice. Report the best bound w* on your instances of families S and L, 
and compare it with the LP bounds of (CFL) and (CFL+) and with z*_IP. 
"""

from cfl_data import family
from part2a import evaluate_w
import numpy as np


def subgradient_method(inst, max_iterations, tolerance, step):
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
        w, x, y = evaluate_w(lam, inst)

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

    best_w_S, best_lambda_S, count_S = subgradient_method(inst_S, max_iterations=5000, tolerance=1e-6, step=100)
    print("w(lambda) result for 2c, Family S:", best_w_S)
    print("# Iterations, Family S:", count_S)


    inst_L = family("L", seed=801, ratio=2)

    best_w_L, best_lambda_L, count_L = subgradient_method(inst_L, max_iterations=1000, tolerance=1e-6, step=5000)
    print("w(lambda) result for 2c, Family L:", best_w_L)
    print("# Iterations, Family L:", count_L)