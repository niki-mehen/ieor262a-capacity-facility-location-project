"""
Part 2(e): add the valid inequality sum_i q_i y_i >= sum_j d_j to the Lagrangian
problem of Part 2(a). For fixed lambda the x-problem of each site is still the
greedy continuous knapsack of Remark 5.3.3; the y-problem becomes a 0-1 knapsack
(Definition 5.1.2), solved exactly by dynamic programming over integer capacity.
Same subgradient method, iterations and step sizes as Part 2(c).

Run from the repo root:  python part2e/part2e.py   (about 5 minutes)
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)          # cfl_data.py lives at the repo root
from cfl_data import family


def arrays(inst):
    I, J = inst["I"], inst["J"]
    c = np.array([[inst["c"][i, j] for j in J] for i in I])
    return np.array(inst["f"], float), np.array(inst["q"], int), np.array(inst["d"], float), c


def site_values(lam, f, q, d, c):
    """Greedy (Remark 5.3.3) per site: v_i = f_i + min sum_j (c_ij - lam_j) x_ij,
    the cost of site i if open, and its shipment xbar_i."""
    red = c - lam[None, :]                     # reduced unit costs
    order = np.argsort(red, axis=1, kind='stable')           # largest savings lam_j - c_ij first
    ds = d[order]
    before = np.cumsum(ds, axis=1) - ds        # demand already served ahead of j
    xs = np.clip(q[:, None] - before, 0, ds)   # fill up to d_j while capacity remains
    xs[np.take_along_axis(red, order, axis=1) >= 0] = 0   # ship only at positive savings
    xbar = np.zeros_like(c)
    np.put_along_axis(xbar, order, xs, axis=1)
    return f + (red * xbar).sum(axis=1), xbar


def knapsack_y(v, q, D):
    """min sum v_i y_i  s.t.  sum q_i y_i >= D, y binary.
    With z = 1 - y: max sum v_i z_i s.t. sum q_i z_i <= Q - D (Definition 5.1.2).
    Only sites with v_i > 0 can be worth closing; sites with v_i <= 0 stay open."""
    b = int(q.sum() - D)
    cand = [i for i in range(len(v)) if v[i] > 0 and q[i] <= b]   # heavier items cannot be closed
    best = np.zeros(b + 1)
    take = np.zeros((len(cand), b + 1), bool)
    for k, i in enumerate(cand):               # DP over items, capacity 0..b
        new = best.copy()
        new[q[i]:] = np.maximum(best[q[i]:], best[:b + 1 - q[i]] + v[i])
        take[k] = new > best
        best = new
    z = np.zeros(len(v), bool)
    cap = b
    for k in range(len(cand) - 1, -1, -1):     # backtrack
        if take[k, cap]:
            z[cand[k]] = True
            cap -= q[cand[k]]
    return (~z).astype(float)


def evaluate_w_knap(lam, f, q, d, c):
    v, xbar = site_values(lam, f, q, d, c)
    y = knapsack_y(v, q, d.sum())
    return lam @ d + v @ y, xbar * y[:, None], y


def subgradient_knap(inst, max_iterations, step, tol=1e-6):
    f, q, d, c = arrays(inst)
    lam = np.zeros(len(d))
    best_w = -np.inf
    for t in range(1, max_iterations + 1):
        w, x, _ = evaluate_w_knap(lam, f, q, d, c)
        best_w = max(best_w, w)
        g = d - x.sum(axis=0)                  # supergradient, Proposition 4.9.1
        if np.all(g <= tol) and abs(lam @ g) <= tol:
            break
        lam = np.maximum(lam + step / t * g / np.linalg.norm(g), 0)   # as in Part 2(c)
    return best_w, t


if __name__ == "__main__":
    prev = pd.read_csv(os.path.join(ROOT, "part2c_results.csv"))
    rows = []
    for fam, step in (("S", 100), ("L", 5000)):
        for seed in (801, 802, 803):
            for ratio in (2, 4, 8):
                inst = family(fam, seed=seed, ratio=ratio)
                w, it = subgradient_knap(inst, 5000, step)
                p = prev[(prev.Family == fam) & (prev.Seed == seed) & (prev.Ratio == ratio)].iloc[0]
                z = p["Integer Optimum (z*_IP)"]
                rows.append(dict(Family=fam, Seed=seed, Ratio=ratio,
                                 w_2c=p["Subgradient Bound"], w_2e=w,
                                 LP_CFLplus=p["LP Bound (CFL+)"], z_IP=z,
                                 gap_2c=100 * (z - p["Subgradient Bound"]) / z,
                                 gap_2e=100 * (z - w) / z, iterations=it))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "part2e_results.csv"), index=False)
