"""Part 3(d): node selection.

Gurobi has no parameter that names a node selection rule, but MIPFocus changes
the order in which it explores the tree, toward finding feasible solutions
(MIPFocus=1) or toward raising the best bound (MIPFocus=3). Compare the two
settings with the solver settings above on (CFL) and (CFL+) for families S and
L. Report node counts, times and the time to the first incumbent, and plot the
incumbent value and the best bound against the nodes explored for one instance.

    python part3d.py            # runs the grid, writes part3d_results.csv,
                                # part3d_trajectory.csv and part3d_trajectory.png
    python part3d.py S          # family S only (S or L; default both)
    python part3d.py --plot     # only re-draws the plot from part3d_trajectory.csv

Every run uses the project solver settings (Presolve=0, Cuts=0, Heuristics=0)
plus the one parameter of the run. A rerun skips the runs already in
part3d_results.csv, so an interrupted family L grid continues where it stopped;
delete the CSV to start over.

Columns of part3d_results.csv beyond those of part3b/part3c:
    First incumbent, First incumbent seconds, First incumbent node
        value of the first integer solution found, and when (MIPSOL callback)
    Optimum found at node   node count when the final incumbent was found
    Heuristic solutions     log lines marked H: incumbents found by a heuristic.
                            Expected 0 with Heuristics=0; MIPFocus=1 still runs
                            Gurobi's root heuristics
    Root bound              bound at the end of the root node (used by part3e.py)
    Feasible                the reported solution satisfies every constraint
"""
import csv
import os
import re
import sys
import tempfile
from itertools import product

import pyomo.environ as pyo
from gurobipy import GRB

from cfl_data import family
from part1 import GUROBI_SETTINGS, build_cfl, build_cfl_track_c

FAMILIES = ("S", "L")
SEEDS = (801, 802, 803)
RATIOS = (2, 4, 8)
TIME_LIMIT = 600                       # seconds per run; reached only on family L

FORMULATIONS = (                       # drop an entry to skip that formulation
    ("CFL", build_cfl, False),
    ("CFL+", build_cfl, True),
    ("Track C", build_cfl_track_c, False),
    ("Track C+", build_cfl_track_c, True),
)
# Track C on family L hits the time limit on most instances (7 of 9 at 1200 s in
# part3c_results.csv), so it is skipped on L to keep the L grid to a few hours.
# Set to () to run every formulation on L.
SKIP_ON_L = ("Track C",)


def formulations_for(fam):
    return [f for f in FORMULATIONS if not (fam == "L" and f[0] in SKIP_ON_L)]


RUNS = (
    ("Default", {}),
    ("MIPFocus=1", {"MIPFocus": 1}),
    ("MIPFocus=3", {"MIPFocus": 3}),
)
# instances whose incumbent/bound history is saved for the plot
PLOT_INSTANCES = (("L", 801, 4), ("S", 801, 4))

RESULTS = "part3d_results.csv"
TRAJECTORY = "part3d_trajectory.csv"
HEADER = [
    "Family", "Seed", "Ratio", "Formulation", "Run",
    "Objective", "Best bound", "Nodes", "Solve seconds", "Status",
    "First incumbent", "First incumbent seconds", "First incumbent node",
    "Optimum found at node", "Heuristic solutions",
    "LP bound", "Root bound", "Cut classes", "Feasible",
]


# ---------------------------------------------------------------------------
# Solve with a callback and read the Gurobi log (shared with part3e.py)

def lp_bound(builder, inst, strengthen):
    """z*_LP of the formulation, under the project solver settings."""
    model = builder(inst, relax=True, strengthen=strengthen)
    pyo.SolverFactory("gurobi_direct").solve(model, options={"OutputFlag": 0, **GUROBI_SETTINGS})
    return pyo.value(model.obj)


def is_feasible(model, tol=1e-5):
    """Every active constraint holds and every integer variable is integral."""
    for con in model.component_data_objects(pyo.Constraint, active=True):
        value = pyo.value(con.body)
        scale = max(1.0, abs(value))
        if con.has_lb() and value < pyo.value(con.lower) - tol * scale:
            return False
        if con.has_ub() and value > pyo.value(con.upper) + tol * scale:
            return False
    for var in model.component_data_objects(pyo.Var, active=True):
        if var.value is not None and var.is_integer() and abs(var.value - round(var.value)) > tol:
            return False
    return True


NODE_LINE = re.compile(r"^([ *H])\s*(\d+)\s+(\d+)\s")
CUT_LINE = re.compile(r"^\s+([A-Za-z][A-Za-z \-]+?):\s+(\d+)\s*$")


def read_log(text):
    """From a Gurobi log: the root bound, the number of heuristic incumbents
    and the cut classes.

    Root bound: BestBd of the last node line with Expl 0 and Unexpl 0, i.e.
    the root LP bound after the last round of cuts. (The later line
    'Expl 0, Unexpl 2' is printed after Gurobi has evaluated the two children
    of the root, so its bound can be higher even with Cuts=0.)"""
    root, heuristic, cuts = None, 0, {}
    lines = text.splitlines()
    in_table = False
    for k, line in enumerate(lines):
        if line.strip().startswith("Expl Unexpl"):
            in_table = True
        elif line.startswith("Cutting planes:"):
            in_table = False
            cuts = {}
            for nxt in lines[k + 1:]:
                m = CUT_LINE.match(nxt)
                if not m:
                    break
                cuts[m.group(1).strip()] = int(m.group(2))
        elif line.startswith("Explored"):
            in_table = False
        elif in_table:
            m = NODE_LINE.match(line)
            if m:
                heuristic += m.group(1) == "H"
                if int(m.group(2)) == 0 and int(m.group(3)) == 0:
                    try:
                        root = float(line.split()[-4])
                    except (ValueError, IndexError):
                        pass
    return root, heuristic, cuts


def solve_logged(model, params, time_limit=TIME_LIMIT):
    """Solve the Pyomo model with GUROBI_SETTINGS plus params. Returns a dict
    of results and the incumbent/bound history [(node, incumbent, bound, seconds)]."""
    history = []
    first = []

    def callback(grb, where):
        if where == GRB.Callback.MIP:
            row = (grb.cbGet(GRB.Callback.MIP_NODCNT), grb.cbGet(GRB.Callback.MIP_OBJBST),
                   grb.cbGet(GRB.Callback.MIP_OBJBND), grb.cbGet(GRB.Callback.RUNTIME))
            if not history or row[:3] != history[-1][:3]:
                history.append(row)
        elif where == GRB.Callback.MIPSOL:
            value = grb.cbGet(GRB.Callback.MIPSOL_OBJ)
            node = grb.cbGet(GRB.Callback.MIPSOL_NODCNT)
            seconds = grb.cbGet(GRB.Callback.RUNTIME)
            if not first:
                first.append((value, seconds, node))
            best = min(value, history[-1][1]) if history else value
            history.append((node, best, grb.cbGet(GRB.Callback.MIPSOL_OBJBND), seconds))

    fd, log_file = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    solver = pyo.SolverFactory("gurobi_persistent")
    solver.set_instance(model)
    grb = solver._solver_model
    options = {"LogToConsole": 0, "OutputFlag": 1, "LogFile": log_file, **GUROBI_SETTINGS, **params}
    if time_limit is not None:
        options["TimeLimit"] = time_limit
    for name, value in options.items():
        grb.setParam(name, value)
    grb.optimize(callback)
    grb.setParam("LogFile", "")                       # close the log before reading it

    has_solution = grb.SolCount > 0
    objective = grb.ObjVal if has_solution else None
    bound = grb.ObjBound if abs(grb.ObjBound) < GRB.INFINITY else None
    out = {
        "Objective": objective,
        "Best bound": bound,
        "Nodes": int(grb.NodeCount),
        "Solve seconds": grb.Runtime,
        "Status": {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "maxTimeLimit"}.get(grb.Status, str(grb.Status)),
    }
    if has_solution:
        solver.load_vars()
        out["Feasible"] = is_feasible(model)
    grb.dispose()

    with open(log_file, encoding="utf-8", errors="replace") as fh:
        root, heuristic, cuts = read_log(fh.read())
    os.remove(log_file)
    if root is None and out["Nodes"] <= 1 and out["Status"] == "optimal":
        root = bound                                  # solved at the root before any node line
    out["Root bound"] = root
    out["Heuristic solutions"] = heuristic
    out["Cut classes"] = "; ".join(f"{k}: {v}" for k, v in cuts.items())
    if first:
        out["First incumbent"], out["First incumbent seconds"], out["First incumbent node"] = first[0]
    if has_solution:
        for node, best, _, _ in history:
            if abs(best - objective) <= 1e-6 * max(1.0, abs(objective)):
                out["Optimum found at node"] = node
                break
    return out, history


def done_runs(path):
    """(family, seed, ratio, formulation, run) already in a results CSV."""
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as fh:
        return {(r["Family"], int(r["Seed"]), int(r["Ratio"]), r["Formulation"], r["Run"])
                for r in csv.DictReader(fh)}


# ---------------------------------------------------------------------------
# Part 3(d)

def main(families=FAMILIES):
    done = done_runs(RESULTS)
    new_file = not os.path.exists(RESULTS)
    new_traj = not os.path.exists(TRAJECTORY)
    with open(RESULTS, "a", newline="", encoding="utf-8") as output, \
         open(TRAJECTORY, "a", newline="", encoding="utf-8") as traj_out:
        writer = csv.DictWriter(output, fieldnames=HEADER)
        traj = csv.writer(traj_out)
        if new_file:
            writer.writeheader()
        if new_traj:
            traj.writerow(["Family", "Seed", "Ratio", "Formulation", "Run",
                           "Node", "Incumbent", "Best bound", "Seconds"])

        for fam, seed, ratio in product(families, SEEDS, RATIOS):
            inst = family(fam, ratio=ratio, seed=seed)
            for name, builder, strengthen in formulations_for(fam):
                z_lp = None
                for run_name, params in RUNS:
                    if (fam, seed, ratio, name, run_name) in done:
                        continue
                    if z_lp is None:
                        z_lp = lp_bound(builder, inst, strengthen)
                    model = builder(inst, strengthen=strengthen)
                    result, history = solve_logged(model, params)
                    writer.writerow({"Family": fam, "Seed": seed, "Ratio": ratio,
                                     "Formulation": name, "Run": run_name,
                                     "LP bound": z_lp, **result})
                    output.flush()
                    if (fam, seed, ratio) in PLOT_INSTANCES:
                        for node, inc, bnd, sec in history:
                            traj.writerow([fam, seed, ratio, name, run_name, node,
                                           inc if inc < GRB.INFINITY else "",
                                           bnd if bnd > -GRB.INFINITY else "", sec])
                        traj_out.flush()
                    print(f"{fam} seed={seed} ratio={ratio} {name} {run_name} "
                          f"nodes={result['Nodes']} seconds={result['Solve seconds']:.3f} "
                          f"first incumbent at {result.get('First incumbent seconds', float('nan')):.3f}s "
                          f"status={result['Status']}", flush=True)


# ---------------------------------------------------------------------------
# Plot: incumbent and best bound against nodes explored, for one instance

COLORS = {"Default": "#257de0", "MIPFocus=1": "#f47230", "MIPFocus=3": "#00b894"}


def plot(formulations=("CFL", "CFL+")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    traj = pd.read_csv(TRAJECTORY)
    res = pd.read_csv(RESULTS)
    for fam, seed, ratio in PLOT_INSTANCES:              # first plot instance that was solved
        sel = traj[(traj.Family == fam) & (traj.Seed == seed) & (traj.Ratio == ratio)]
        if len(sel):
            break
    fig, axes = plt.subplots(1, len(formulations), figsize=(6.2 * len(formulations), 4.4), squeeze=False)
    for ax, form in zip(axes[0], formulations):
        rows = res[(res.Family == fam) & (res.Seed == seed) & (res.Ratio == ratio) & (res.Formulation == form)]
        z_ip = rows.loc[rows.Status == "optimal", "Objective"].min()
        z_lp = rows["LP bound"].iloc[0]
        lo, hi = z_lp - 0.15 * (z_ip - z_lp), z_ip + 0.6 * (z_ip - z_lp)
        above = []
        for run_name, _ in RUNS:
            t = sel[(sel.Formulation == form) & (sel.Run == run_name)].sort_values("Node", kind="stable")
            # before the root LP is solved Gurobi reports a trivial bound; start at the root LP
            bound = t["Best bound"].where(t["Best bound"] >= z_lp - 1e-6 * abs(z_lp))
            ax.step(t.Node, t.Incumbent, where="post", color=COLORS[run_name], lw=2,
                    label=f"{run_name}: incumbent")
            ax.step(t.Node, bound, where="post", color=COLORS[run_name], lw=2, ls="--",
                    label=f"{run_name}: best bound")
            if (t.Incumbent > hi).any():
                above.append(run_name)
        for value, label in ((z_ip, "z*_IP"), (z_lp, "z*_LP")):
            ax.axhline(value, color="#666666", lw=1, ls=":")
            ax.text(ax.get_xlim()[1], value, "  " + label, va="center", color="#666666", fontsize=8)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("nodes explored")
        ax.set_ylabel("objective value")
        title = f"({form}) family {fam}, seed {seed}, ratio {ratio}"
        if above:
            title += f"\nfirst incumbent of {', '.join(above)} above the axis"
        ax.set_title(title, loc="left", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig("part3d_trajectory.png", dpi=200, bbox_inches="tight")
    print("wrote part3d_trajectory.png")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        main([a for a in sys.argv[1:] if a in FAMILIES] or FAMILIES)
    plot()
