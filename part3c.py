import csv
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from time import perf_counter

import pyomo.environ as pyo
from gurobipy import GRB

from cfl_data import family
from cfl_model import GUROBI_SETTINGS
from part1 import build_cfl, build_cfl_track_c


FAMILIES = ("S", "L")
SEEDS = (801, 802, 803)
RATIOS = (2, 4, 8)
TIME_LIMIT = 1200

FORMULATIONS = (
    ("CFL", build_cfl, False, False),
    ("CFL+", build_cfl, True, False),
    ("Track C", build_cfl_track_c, False, True),
    ("Track C+", build_cfl_track_c, True, True),
)
RUNS = (
    ("Default", -1, False),
    ("Most fractional", 2, False),
    ("Strong", 3, False),
    ("MIP start", -1, True),
)

def set_greedy_start(model, inst, track_c):
    #set initial facility and shipment values
    sites, customers = inst["I"], inst["J"]
    demand, shipping_cost = inst["d"], inst["c"]
    total_demand = sum(demand[j] for j in customers)

    # Estimate each site's shipping cost per unit giving more weight to customers with larger demands
    average_shipping = {i: sum(demand[j] * shipping_cost[i, j] for j in customers) / total_demand for i in sites}

    modules = [(i, "small", inst["q"][i], inst["f"][i]) for i in sites]
    if track_c:
        modules.extend((i, "large", inst["q2"][i], inst["f2"][i]) for i in sites)

    opened = {}
    remaining_capacity = {}
    uncovered = total_demand

    #open modules until their combined capacity covers total demand (enfore that choosing a module rules out any other module at the same site)
    while uncovered > 0:
        available = (module for module in modules if module[0] not in opened)
        site, size, capacity, _ = min(
            available,
            key=lambda module: (module[3] / min(module[2], uncovered) + average_shipping[module[0]]),
        )

        opened[site] = size
        remaining_capacity[site] = capacity
        uncovered -= capacity

    for i in sites:
        if track_c:
            model.s[i].set_value(int(opened.get(i) == "small"))
            model.l[i].set_value(int(opened.get(i) == "large"))
        else:
            model.y[i].set_value(int(i in opened))

    for shipment in model.x.values():
        shipment.set_value(0)

    # Serve larger customers first. Split a shipment when a site fills up.
    for j in sorted(customers, key=lambda j: demand[j], reverse=True):
        remaining = demand[j]
        for i in sorted(opened, key=lambda i: shipping_cost[i, j]):
            amount = min(remaining, remaining_capacity[i])
            model.x[i, j].set_value(amount)
            remaining_capacity[i] -= amount
            remaining -= amount
            if remaining == 0:
                break

    return pyo.value(model.obj)


def solve_run(model, var_branch, use_start):
    options = dict(GUROBI_SETTINGS)
    if var_branch != -1:
        options["VarBranch"] = var_branch
    if TIME_LIMIT is not None:
        options["TimeLimit"] = TIME_LIMIT

    # Keep the solver log for the warm start so we can check it was loaded.
    log = StringIO()
    with pyo.SolverFactory("gurobi_direct") as solver:
        with redirect_stdout(log):
            result = solver.solve(model, options=options, warmstart=use_start, tee=use_start, load_solutions=False,)
        gurobi_model = solver._solver_model
        objective = gurobi_model.ObjVal if gurobi_model.SolCount else None
        bound = gurobi_model.ObjBound
        nodes = int(gurobi_model.NodeCount)
        seconds = gurobi_model.Runtime

    start_loaded = None
    if use_start:
        start_loaded = "Loaded user MIP start" in log.getvalue()
        if not start_loaded:
            print(log.getvalue())

    if abs(bound) >= GRB.INFINITY:
        bound = None
    return objective, bound, nodes, seconds, str(result.solver.termination_condition), start_loaded


def main():
    with open("part3c_results.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow([
            "Family", "Seed", "Ratio", "Formulation", "Run", "VarBranch",
            "Objective", "Best bound", "Nodes", "Solve seconds", "Status",
            "MIP start objective", "MIP start seconds", "MIP start loaded",
        ])

        for fam, seed, ratio in product(FAMILIES, SEEDS, RATIOS):
            inst = family(fam, ratio=ratio, seed=seed)
            for name, builder, strengthen, track_c in FORMULATIONS:
                for run_name, var_branch, use_start in RUNS:
                    model = builder(inst, strengthen=strengthen)
                    start_objective, start_seconds = None, None
                    if use_start:
                        start_time = perf_counter()
                        start_objective = set_greedy_start(model, inst, track_c)
                        start_seconds = perf_counter() - start_time

                    objective, bound, nodes, seconds, status, loaded = solve_run(
                        model, var_branch, use_start
                    )
                    writer.writerow([
                        fam, seed, ratio, name, run_name, var_branch,
                        objective, bound, nodes, seconds, status,
                        start_objective, start_seconds, loaded,
                    ])
                    output.flush()
                    print(
                        f"{fam} seed={seed} ratio={ratio} {name} {run_name} "
                        f"nodes={nodes} seconds={seconds:.3f} status={status}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()