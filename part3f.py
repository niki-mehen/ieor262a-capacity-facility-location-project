"""
Part 3(f): Scaling experiment.

Run Gurobi with the project solver settings (Presolve=0, Cuts=0, Heuristics=0)
and a time limit on instances with |I| = 20, 40, 60, 80, 100 sites and
|J| = 5|I| customers, generated with generate(m, n, ratio, seed).  Plot the
node count and the solve time against |I| on a log scale, together with the
number of y vectors that enumeration would examine (2^|I| for CFL, 3^|I| for
Track C, where each site is closed, small or large), and compare with
Section 5.1.8.

    python part3f.py          # runs the grid, writes part3f_results.csv and part3f_scaling.png
    python part3f.py --plot   # only re-draws the plot from part3f_results.csv

"""
import sys
import pandas as pd
import numpy as np
import pyomo.environ as pyo

from cfl_data import generate
from part1 import build_cfl, build_cfl_track_c, GUROBI_SETTINGS

SIZES = [20, 40, 60, 80, 100]          # |I|;  |J| = 5|I|
SEEDS = [801, 802, 803]                # Team 8
RATIO = 4
TIME_LIMIT = 60                        # seconds per run
FORMULATIONS = {                       # drop an entry to skip that formulation
    'CFL': build_cfl,
    'CFL+': lambda inst: build_cfl(inst, strengthen=True),
    'TrackC': build_cfl_track_c,
    'TrackC+': lambda inst: build_cfl_track_c(inst, strengthen=True),
}
RESULTS_CSV = 'part3f_results.csv'
PLOT_FILE = 'part3f_scaling.png'


def solve_limited(M, time_limit=TIME_LIMIT):
    """Solve M under GUROBI_SETTINGS with a time limit. When the limit is hit: it returns Gurobi's status,
    incumbent (None if there is none), best bound, gap, node count and time."""
    opt = pyo.SolverFactory('gurobi_direct')
    opt.solve(M, load_solutions=False,
              options={'OutputFlag': 0, **GUROBI_SETTINGS, 'TimeLimit': time_limit})
    g = opt._solver_model
    has_sol = g.SolCount > 0
    if has_sol:
        opt.load_vars()
    return dict(
        status={2: 'optimal', 9: 'time_limit'}.get(g.Status, f'status_{g.Status}'),
        z=g.ObjVal if has_sol else None,
        bound=g.ObjBound,
        gap=g.MIPGap if has_sol else None,
        nodes=g.NodeCount,
        time=g.Runtime,
    )


def check_feasible(M, inst):
    """Consistency check (rule 2): the loaded solution meets every demand and
    respects every site's capacity."""
    for j in inst['J']:
        if abs(sum(pyo.value(M.x[i, j]) for i in inst['I']) - inst['d'][j]) > 1e-4:
            return False
    for i in inst['I']:
        shipped = sum(pyo.value(M.x[i, j]) for j in inst['J'])
        if hasattr(M, 'y'):
            cap = inst['q'][i] * round(pyo.value(M.y[i]))
        else:
            cap = inst['q'][i] * round(pyo.value(M.s[i])) + inst['q2'][i] * round(pyo.value(M.l[i]))
        if shipped > cap + 1e-4:
            return False
    return True


def run_grid():
    rows = []
    for m in SIZES:
        for seed in SEEDS:
            inst = generate(m=m, n=5 * m, ratio=RATIO, seed=seed)
            for name, build in FORMULATIONS.items():
                M = build(inst)
                r = solve_limited(M)
                feasible = check_feasible(M, inst) if r['z'] is not None else None
                rows.append(dict(formulation=name, m=m, n=5 * m, seed=seed, ratio=RATIO,
                                 **r, feasible=feasible))
                z = None if r['z'] is None else round(r['z'], 2)
                print(f"{name:6s} m={m:3d} seed={seed}  {r['status']:10s} z={z}  "
                      f"nodes={r['nodes']:.0f}  time={r['time']:.1f}s  feasible={feasible}")
                pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)   # save as we go
    return pd.DataFrame(rows)


def plot(df):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sizes = np.array(sorted(df['m'].unique()))
    for ax, col, label in [(axes[0], 'nodes', 'nodes explored'), (axes[1], 'time', 'time (s)')]:
        for name, sub in df.groupby('formulation'):
            mean = sub.groupby('m')[col].mean()
            line, = ax.plot(mean.index, mean.values, 'o-', label=f'{name} (mean over seeds)')
            done = sub[sub['status'] == 'optimal']
            hit = sub[sub['status'] != 'optimal']
            ax.scatter(done['m'], done[col], color=line.get_color(), alpha=0.35, s=15)
            if len(hit):
                ax.scatter(hit['m'], hit[col], color=line.get_color(), marker='^', s=40,
                           label=f'{name} hit time limit')
        if col == 'nodes':
            ax.plot(sizes, 2.0 ** sizes, 'k--', label=r'$2^{|I|}$ (CFL enumeration)')
            if df['formulation'].str.startswith('TrackC').any():
                ax.plot(sizes, 3.0 ** sizes, 'k:', label=r'$3^{|I|}$ (Track C enumeration)')
        ax.set_yscale('log')
        ax.set_xlabel('number of sites |I|  (|J| = 5|I|)')
        ax.set_ylabel(label)
        ax.set_xticks(sizes)
        ax.legend(fontsize=8)
        ax.grid(True, which='both', alpha=0.3)
    fig.suptitle(f'Part 3(f): scaling, ratio {RATIO}, time limit {TIME_LIMIT}s')
    fig.tight_layout()
    fig.savefig(PLOT_FILE, dpi=150)
    print('saved', PLOT_FILE)


if __name__ == '__main__':
    df = pd.read_csv(RESULTS_CSV) if '--plot' in sys.argv else run_grid()
    plot(df)
