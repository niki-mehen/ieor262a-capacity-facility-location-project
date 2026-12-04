"""
Consistency checks for Part 2(e). Run from the repo root:  python part2e/test_part2e.py
(or with pytest). The checks run in a few seconds; they do not rerun the subgradient method.
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from cfl_data import family
import part2e as e

RESULTS = pd.read_csv(os.path.join(HERE, "part2e_results.csv"))
PART2C = pd.read_csv(os.path.join(ROOT, "part2c_results.csv"))


def reference_w(lam, inst):
    """Part 2(a) evaluation written loop by loop, as in part2d_initial.py with the d_j cap."""
    I, J = inst["I"], inst["J"]
    w = sum(lam[j] * inst["d"][j] for j in J)
    for i in I:
        rc = {j: inst["c"][i, j] - lam[j] for j in J}
        rem, s = inst["q"][i], 0.0
        for j in sorted(J, key=lambda j: rc[j]):
            if rc[j] >= 0 or rem <= 0:
                break
            a = min(inst["d"][j], rem)
            s, rem = s + rc[j] * a, rem - a
        w += min(0.0, inst["f"][i] + s)
    return w


def test_greedy_matches_part2a():
    rng = np.random.default_rng(0)
    for fam in "SL":
        inst = family(fam, seed=801, ratio=4)
        f, q, d, c = e.arrays(inst)
        for _ in range(10):
            lam = rng.uniform(0, 60, len(d))
            v, _ = e.site_values(lam, f, q, d, c)
            assert abs(lam @ d + np.minimum(v, 0).sum() - reference_w(dict(enumerate(lam)), inst)) < 1e-6


def test_knapsack_is_exact():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = int(rng.integers(2, 10))
        v, q = rng.normal(0, 10, n), rng.integers(1, 20, n)
        D = int(rng.integers(0, q.sum() + 1))
        best = min(v @ np.array(y) for y in itertools.product((0, 1), repeat=n) if q @ np.array(y) >= D)
        y = e.knapsack_y(v, q, D)
        assert q @ y >= D and abs(v @ y - best) < 1e-9


def test_bounds_are_consistent():
    m = RESULTS.merge(PART2C, on=["Family", "Seed", "Ratio"])
    assert len(m) == 18
    assert (m.w_2e <= m.z_IP + 1e-6).all()                         # w* <= z*_IP
    assert (m.w_2e >= m["Subgradient Bound"] - 1e-6).all()        # knapsack never lowers the bound
    assert np.allclose(m.z_IP, m["Integer Optimum (z*_IP)"])
    assert np.allclose(m.LP_CFLplus, m["LP Bound (CFL+)"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
