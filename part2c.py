"""
Part 2c: Implement the subgradient method of Section 4.9.2 with a step size rule of 
your choice. Report the best bound w* on your instances of families S and L, 
and compare it with the LP bounds of (CFL) and (CFL+) and with z*_IP. 
"""

from cfl_data import family
from part2a import evaluate_w
import numpy as np


def subgradient_method(inst):
    # Step 1: Initialize problem, and lambda
    
    # Set up instance
    I = inst["I"]
    J = inst["J"]
    D = inst["d"]

    # Define initial values
    best_w = -np.inf
    lam = {j: 0.0 for j in J}
    best_lambda = lam.copy()


    # Step 2: Evaluate w by computing x_t. If g(x_t) <= 0 and (lambda)g(x) = 0, stop
    for j in range(1, max_iter+1):
        w, x, y = evaluate_w(lam, inst)

        if w > best_w:
            best_w = w
            best_lambda = lam.copy()

        # Calculate subgradient, g(x_t)
        g = {j: D[j] - sum(x[i, j] for i in I) for j in J}

    # Step 3: set d_t and update lambda. Increment t and return to Step 2.
    
    return best_w, best_lambda


if __name__ == '__main__':
    inst = family("S", seed=802, ratio=4)

