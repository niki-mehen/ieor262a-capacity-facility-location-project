# IEOR 262A Capacity Facility Location Project

This repository contains the IEOR 262A capacitated facility location project
submitted for **Team 8**.

It includes the Python/Pyomo implementation and experiment scripts for Parts
1-3: the base CFL and strengthened CFL+ models, Track C modular-capacity
extensions, Lagrangian relaxation and subgradient experiments, capacity-valid
inequalities, Gurobi branching and heuristic comparisons, cut generation,
node-selection experiments, and scaling studies. Generated LP/IP instances,
CSV result tables, and plots are also stored in the repository.

## Setup

Run all commands from the repository root.

```bash
python -m pip install pyomo gurobipy numpy pandas
```

Gurobi is required for the LP and integer-program scripts. A working Gurobi
installation and license must be available to `gurobipy`.

Generate or inspect a single instance:

```bash
python cfl_data.py
python -c "from cfl_data import family; inst = family('S', ratio=4, seed=801); print(len(inst['I']), len(inst['J']))"
```

Families are defined in `cfl_data.py`:

| Family | Sites (`m`) | Customers (`n`) |
|---|---:|---:|
| `S` | 20 | 80 |
| `L` | 100 | 500 |

The experiment grid uses seeds `801`, `802`, and `803` and capacity ratios
`2`, `4`, and `8`. Instance names use the form
`cfl_<family>_r<ratio>_s<seed>_lp.lp`.

## Part 1: Models and strengthening

`cfl_model.py` is the starter implementation. It builds CFL, writes LP/IP files,
solves one example, reports branch-and-bound nodes, and demonstrates a
branch-and-bound node bound.

```bash
python cfl_model.py
```

`part1.py` contains the reusable model builders used by the rest of the project:

- `build_cfl(...)`: original CFL model
- `build_cfl_track_c(...)`: Track C modular-capacity model
- `solve(...)`: Gurobi solve helper
- `write_lp(...)`: LP-file writer

Run the Part 1 experiment summary for the example instance
(Family `S`, ratio `4`, seed `801`):

```bash
python part1.py
```

It prints the CFL, CFL+, and modular-capacity IP/LP objective values and writes
`part1_summary.csv`.

LP and IP files are stored in `instances/`; they can also be solved directly:

```bash
gurobi_cl ResultFile=sol.sol instances/cfl_S_r4_s801_lp.lp
```

## Part 2(a): Lagrangian evaluation

`part2a.py` evaluates \(w(\lambda)\) for CFL while dualizing the demand
constraints. It solves the remaining x/y problem with a greedy continuous
knapsack at each site.

```bash
python part2a.py
```

The example uses Family `S`, ratio `4`, seed `802`, and \(\lambda=40\). It prints
the bound and open sites.

## Part 2(b)

Part 2(b) is the theoretical subproblem development based on `evaluate_w` in
`part2a.py`; no separate script or CSV is present for this subsection.

## Part 2(c): Subgradient bound

Run a two-instance demonstration:

```bash
python part2c.py
```

This prints the subgradient bound for:

- Family `S`, ratio `4`, seed `801`
- Family `L`, ratio `2`, seed `801`

Run the complete 18-instance experiment grid:

```bash
python part2c_results.py
```

The script writes `part2c_results.csv` with family, seed, ratio, subgradient
bound, CFL LP bound, CFL+ LP bound, integer optimum, and percentage gaps.

## Part 2(d): Remove the \(x_{ij}\le d_j\) bound

Run a small demonstration of the unbounded Lagrangian subproblem:

```bash
python part2d_initial.py
```

Run the full grid:

```bash
python part2d_results.py
```

This writes `part2d_results.csv` with the unbounded-subproblem bounds and
iteration counts.

Initialize the subgradient method from the CFL+ demand duals:

```bash
python part2d_lp.py
```

This writes `part2d_lp_results.csv`. LP files for every instance are generated
or reused in `instances/`.

## Part 2(e): Capacity-valid-inequality bound

This step adds
\(\sum_i q_i y_i \ge \sum_j d_j\) to the Lagrangian y-subproblem and solves the
y-part exactly with dynamic programming.

```bash
python part2e.py
```

The script requires `part2c_results.csv`; it evaluates all 18 instances and writes
`part2e_results.csv`. It compares the Part 2(c) bound, Part 2(e) bound, CFL+
LP bound, and integer optimum.

Expected status for large instances is approximately five minutes; the exact
runtime depends on the Gurobi and hardware configuration.

## Track C / Modular-capacity extension

Track C replaces each fixed-capacity facility with small and large modules and
is implemented by `build_cfl_track_c(...)`.

Run the complete modular-capacity subgradient experiment:

```bash
python part2c_extension.py
```

The canonical saved table is `part2c_extension_results.csv`. Note that this
script currently writes `part2c_extension_results_3.csv` when rerun; rename or
copy that file to the canonical name if the latest run is to replace it.

Run the no-\(x_{ij}\le d_j\) modular-capacity experiment:

```bash
python part2d_extension.py
```

It writes `part2d_extension_results2.csv` when rerun. The repository copy is
stored as `part2d_extension_results.csv`.

Initialize the Track C unbounded subgradient method from CFL+ duals:

```bash
python part2d_lp_extension.py
```

This writes `part2d_lp_extension_results.csv`.

## Part 3(b): Heuristics and branch-and-bound

`part3b.py` runs CFL, CFL+, Track C, and Track C+ on families `S` and `L`,
seeds `801`--`803`, and ratios `2`, `4`, and `8`. It compares Gurobi primal
heuristics disabled (`Heuristics=0`) with the default heuristic setting
(`Heuristics=0.05`) and reports objective values, nodes, solve time, and root
gap.

```bash
python part3b.py
```

This writes `part3b_results.csv`.

## Part 3(c): Branching rules and MIP starts

`part3c.py` compares Gurobi's default branching, most-fractional branching,
strong branching, and a greedy MIP start across CFL, CFL+, Track C, and Track
C+. The experiment covers the same family, seed, and ratio grid as Part 3(b).

```bash
python part3c.py
```

This writes `part3c_results.csv` with objectives, best bounds, nodes, solve
times, statuses, and MIP-start details.

## Part 3(d): Node selection

`part3d.py` compares Gurobi's default MIP strategy with `MIPFocus=1` and
`MIPFocus=3` for CFL and CFL+ models. It records node counts, solve times,
first-incumbent timing, optimality information, root bounds, feasibility, and
incumbent/bound trajectories.

```bash
python part3d.py
python part3d.py S  # Family S only
python part3d.py L  # Family L only
python part3d.py --plot
```

This writes `part3d_results.csv`. A rerun skips result rows already present.
The script also writes `part3d_trajectory.csv` and
`part3d_trajectory.png` for the saved trajectory instances.

## Part 3(e): Cut generation

`part3e.py` evaluates Gurobi cuts with all cut classes (`Cuts=2`) and implied
bound cuts only (`Cuts=0, ImpliedCuts=2`) for CFL, CFL+, Track C, and Track C+.
It reports root bounds, fraction of the root gap closed, and cut classes
observed in the solver logs.

```bash
python part3e.py
python part3e.py S  # Family S only
python part3e.py L  # Family L only
python part3e.py --plot
```

This writes `part3e_results.csv` and, when plotting, `part3e_gap_closed.png`.
The default rows are copied from `part3d_results.csv` when available.

## Part 3(f): Scaling experiment

`part3f.py` evaluates CFL, CFL+, Track C, and Track C+ on generated instances
with 20, 40, 60, 80, and 100 sites (`|J| = 5|I|`), seeds `801`--`803`, capacity
ratio `4`, and a 1,200-second Gurobi time limit.

```bash
python part3f.py
python part3f.py --plot
```

The grid writes `part3f_results_w20.csv` and `part3f_scaling_w20.png`.

## Result files

| File | Contents |
|---|---|
| `part1_summary.csv` | Part 1 CFL/CFL+/modular-capacity IP and LP values |
| `part2c_results.csv` | Base-model subgradient and LP/IP comparison grid |
| `part2d_results.csv` | Unbounded base-model subgradient bounds |
| `part2d_lp_results.csv` | Unbounded bounds started from CFL+ dual values |
| `part2e_results.csv` | Knapsack-valid-inequality bounds compared with Part 2(c) |
| `part2c_extension_results.csv` | Track C subgradient and LP/IP comparison grid |
| `part2d_extension_results.csv` | Unbounded Track C subgradient bounds |
| `part2d_lp_extension_results.csv` | Unbounded Track C bounds started from CFL+ dual values |
| `part3b_results.csv` | Heuristic and branch-and-bound experiment grid |
| `part3c_results.csv` | Branching-rule and MIP-start experiment grid |
| `part3d_results.csv` | MIP focus/node-selection experiment grid |
| `part3d_trajectory.csv` | Incumbent and bound history for selected Part 3(d) instances |
| `part3d_trajectory.png` | Incumbent and bound trajectory plot |
| `part3e_results.csv` | Cut-generation bounds, gap closure, nodes, and times |
| `part3e_gap_closed.png` | Root gap closed by cut settings |
| `part3f_results_w20.csv` | Scaling grid with 20 minute time limit|
| `part3f_scaling_w20.png` | Scaling plot with 20 minute time limit |


The `Results Copies/` directory contains additional snapshots of selected CSV
outputs.

