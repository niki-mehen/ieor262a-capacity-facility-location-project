"""Part 3(e): cut generation.

Turn cuts back on, once for all classes (Cuts=2) and once for implied bound cuts
alone (Cuts=0 with ImpliedCuts=2). For (CFL) and (CFL+) on families S and L,
report the bound z_root at the end of the root node, the fraction of the root
gap it closes, (z_root - z*_LP)/(z*_IP - z*_LP), the node count and the time,
and list the cut classes that the log of the Cuts=2 run reports.

    python part3e.py            # runs the grid, writes part3e_results.csv and part3e_gap_closed.png
    python part3e.py S          # family S only (S or L; default both)
    python part3e.py --plot     # only re-draws the plot from part3e_results.csv

The Default run (project solver settings, cuts off) is the same as the Default
run of Part 3(d): it is copied from part3d_results.csv when that file has it,
so run part3d.py first to avoid solving it twice. A rerun skips the runs
already in part3e_results.csv.

Columns of part3e_results.csv beyond those of part3d_results.csv:
    Integer optimum       z*_IP: best objective over the runs of the instance
                          that finished optimal; CFL and CFL+ share it, and so do
                          Track C and Track C+
    Root gap closed       (Root bound - LP bound) / (Integer optimum - LP bound),
                          with the LP bound of the same formulation
    LP bound (strong)     z*_LP of CFL+ (for CFL, CFL+) or Track C+ (for Track C, Track C+)
    Root bound vs strong LP   (Root bound - LP bound (strong)) / Integer optimum:
                          about 0 when the cuts reach the LP bound of the strong formulation
"""
import csv
import os
import sys
from itertools import product

import pandas as pd

from cfl_data import family
from part3d import (FAMILIES, FORMULATIONS, RATIOS, SEEDS, HEADER, done_runs, formulations_for,
                    lp_bound, solve_logged)

RUNS = (
    ("Default", {}),
    ("Cuts=2", {"Cuts": 2}),
    ("ImpliedCuts=2", {"Cuts": 0, "ImpliedCuts": 2}),
)
RESULTS = "part3e_results.csv"
STRONG = {"CFL": "CFL+", "CFL+": "CFL+", "Track C": "Track C+", "Track C+": "Track C+"}


def default_rows():
    """Default runs already solved by part3d.py, keyed like done_runs."""
    if not os.path.exists("part3d_results.csv"):
        return {}
    with open("part3d_results.csv", newline="", encoding="utf-8") as fh:
        return {(r["Family"], int(r["Seed"]), int(r["Ratio"]), r["Formulation"], r["Run"]): r
                for r in csv.DictReader(fh) if r["Run"] == "Default"}


def main(families=FAMILIES):
    done = done_runs(RESULTS)
    from_3d = default_rows()
    new_file = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=HEADER, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for fam, seed, ratio in product(families, SEEDS, RATIOS):
            inst = family(fam, ratio=ratio, seed=seed)
            for name, builder, strengthen in formulations_for(fam):
                for run_name, params in RUNS:
                    key = (fam, seed, ratio, name, run_name)
                    if key in done:
                        continue
                    if key in from_3d:
                        writer.writerow(from_3d[key])
                        output.flush()
                        print(f"{fam} seed={seed} ratio={ratio} {name} {run_name} copied from part3d_results.csv")
                        continue
                    model = builder(inst, strengthen=strengthen)
                    result, _ = solve_logged(model, params)
                    writer.writerow({"Family": fam, "Seed": seed, "Ratio": ratio,
                                     "Formulation": name, "Run": run_name,
                                     "LP bound": lp_bound(builder, inst, strengthen), **result})
                    output.flush()
                    print(f"{fam} seed={seed} ratio={ratio} {name} {run_name} "
                          f"nodes={result['Nodes']} seconds={result['Solve seconds']:.3f} "
                          f"root bound={result['Root bound']} status={result['Status']}", flush=True)
    add_gap_columns()


def add_gap_columns():
    """Add Integer optimum, Root gap closed and the comparison with the strong
    formulation's LP bound, now that every run of an instance is known."""
    df = pd.read_csv(RESULTS)
    df = df[[c for c in df.columns if c in HEADER]]           # drop columns of an earlier pass
    df["Model"] = df["Formulation"].str.rstrip("+")
    optimal = df[df["Status"] == "optimal"]
    z_ip = optimal.groupby(["Family", "Seed", "Ratio", "Model"])["Objective"].min()
    df["Integer optimum"] = [z_ip.get(k) for k in zip(df.Family, df.Seed, df.Ratio, df.Model)]
    lp = df.groupby(["Family", "Seed", "Ratio", "Formulation"])["LP bound"].first()
    df["LP bound (strong)"] = [lp.get((f, s, r, STRONG[m])) for f, s, r, m in
                               zip(df.Family, df.Seed, df.Ratio, df.Formulation)]
    df["Root gap closed"] = (df["Root bound"] - df["LP bound"]) / (df["Integer optimum"] - df["LP bound"])
    df["Root bound vs strong LP"] = (df["Root bound"] - df["LP bound (strong)"]) / df["Integer optimum"]
    df = df.drop(columns="Model")
    df.to_csv(RESULTS, index=False)

    pd.set_option("display.width", 200)
    summary = (df.groupby(["Family", "Formulation", "Run"], sort=False)
                 .agg(runs=("Nodes", "size"), gap_closed=("Root gap closed", "mean"),
                      vs_strong_lp=("Root bound vs strong LP", "mean"),
                      nodes=("Nodes", "median"), seconds=("Solve seconds", "median")))
    print("\nMean root gap closed, median nodes and seconds:")
    print(summary.round(4).to_string())

    print("\nCut classes in the Cuts=2 runs (total cuts, runs in which the class appears):")
    for (fam, form), g in df[df.Run == "Cuts=2"].groupby(["Family", "Formulation"], sort=False):
        totals, runs = {}, {}
        for text in g["Cut classes"].fillna(""):
            for item in filter(None, text.split("; ")):
                cls, n = item.rsplit(": ", 1)
                totals[cls] = totals.get(cls, 0) + int(n)
                runs[cls] = runs.get(cls, 0) + 1
        listed = ", ".join(f"{c} {totals[c]} ({runs[c]}/{len(g)})"
                           for c in sorted(totals, key=lambda c: -totals[c]))
        print(f"  {fam} {form}: {listed}")


COLORS = {"Default": "#257de0", "Cuts=2": "#f47230", "ImpliedCuts=2": "#00b894"}


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    df = pd.read_csv(RESULTS)
    fams = [f for f in FAMILIES if f in set(df.Family)]
    forms = [f for f, _, _ in FORMULATIONS if f in set(df.Formulation)]
    fig, axes = plt.subplots(1, len(fams), figsize=(5.8 * len(fams), 4), squeeze=False)
    width = 0.26
    for ax, fam in zip(axes[0], fams):
        mean = df[df.Family == fam].groupby(["Formulation", "Run"])["Root gap closed"].mean()
        x = np.arange(len(forms))
        for k, (run_name, _) in enumerate(RUNS):
            values = [mean.get((f, run_name), np.nan) for f in forms]
            bars = ax.bar(x + (k - 1) * width, values, width=width - 0.03, color=COLORS[run_name],
                          label=run_name, edgecolor="white")
            for b, v in zip(bars, values):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.015, f"{v:.0%}",
                            ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x, forms)
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylabel("root gap closed (mean)")
        ax.set_title(f"family {fam}", loc="left", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig("part3e_gap_closed.png", dpi=200, bbox_inches="tight")
    print("wrote part3e_gap_closed.png")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        main([a for a in sys.argv[1:] if a in FAMILIES] or FAMILIES)
    plot()
