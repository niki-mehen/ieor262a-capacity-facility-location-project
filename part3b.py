"""Solve your instances of families S and L with Gurobi, for (CFL) and (CFL+), once with
the solver settings above, so that Gurobi runs close to the plain branch and bound of
Section 5.3, and once with Gurobi’s primal heuristics turned back on (Heuristics=0.05,
Gurobi’s default). Report node counts, times and root gaps, and explain the differences,
using the parts of Theorem 5.3.1 that justify pruning"""


import csv
from contextlib import redirect_stdout
from io import StringIO
from itertools import product

from cfl_data import family
from cfl_model import build_cfl, solve
from part1 import build_cfl_track_c

FAMILIES = ("S", "L")
SEEDS = (801, 802, 803)
RATIOS = (2, 4, 8)

FORMULATIONS = (
    ("CFL", build_cfl, False),
    ("CFL+", build_cfl, True),
    ("Track C", build_cfl_track_c, False),
    ("Track C+", build_cfl_track_c, True),
)

#codex generated function to track guirobi output
def read_root_gap(log, nodes):
    """Read the last gap reported at the root. Return a blank if unavailable."""
    lines = log.splitlines()
    # If the solve finishes at the root, the final gap is the root gap.
    if nodes <= 1:
        for line in reversed(lines):
            if line.startswith("Best objective"):
                return float(line.split()[-1].rstrip("%"))
    gap = ""
    for line in lines:
        # Progress rows start with explored and unexplored node counts.
        # H and * can appear before the counts when a solution is found.
        fields = line.lstrip(" H*").split()
        if len(fields) < 2 or not all(field.isdigit() for field in fields[:2]):
            continue
        if fields[0] != "0":
            break
        for field in fields[2:]:
            if field.endswith("%"):
                gap = float(field[:-1])
    return gap


def main():
    with open("part3b_results.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["Family", "Seed", "Ratio", "Formulation", "Heuristics", 
                         "Objective", "Nodes", "Seconds", "Root gap (%)",])
        
        for fam, seed, ratio in product(FAMILIES, SEEDS, RATIOS):
            inst = family(fam, ratio=ratio, seed=seed)
            for name, builder, strengthen in FORMULATIONS:
                for heuristics in (0, 0.05):
                    model = builder(inst, relax=False, strengthen=strengthen)
                    log = StringIO()
                    with redirect_stdout(log):
                        objective, nodes, seconds = solve(model, display=True, Heuristics=heuristics, TimeLimit =1200)
                    gap = read_root_gap(log.getvalue(), nodes)
                    writer.writerow([fam, seed, ratio, name, heuristics, objective, int(nodes), seconds, gap,])
                    output.flush()

                    print(
                        f"{fam} seed={seed} ratio={ratio} {name} "
                        f"Heuristics={heuristics:g} nodes={int(nodes)} "
                        f"seconds={seconds:.3f}"
                    )

if __name__ == "__main__":
    main()