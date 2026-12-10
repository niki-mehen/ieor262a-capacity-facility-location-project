import pandas as pd
import numpy as np

# Load experiment results
df = pd.read_csv("part2c_extension_results.csv")

TOL = 1e-6

def check_bounds(row):
    checks = {
        "CFL LP <= IP":
            row["LP Bound (CFL)"] <= row["Integer Optimum"] + TOL,

        "CFL+ LP <= IP":
            row["LP Bound (CFL+)"] <= row["Integer Optimum"] + TOL,

        "Subgradient <= IP":
            row["Subgradient Bound"] <= row["Integer Optimum"] + TOL,

        "CFL LP <= CFL+ LP":
            row["LP Bound (CFL)"] <= row["LP Bound (CFL+)"] + TOL,
    }

    return checks


# Run checks for every instance
print("=== BOUND CONSISTENCY CHECKS ===")

for _, row in df.iterrows():
    checks = check_bounds(row)

    instance = (
        f'{row["Family"]}, Seed {row["Seed"]}, '
        f'Ratio {row["Ratio"]}'
    )

    print(f"\n{instance}")

    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}: {name}")


# Summary
print("\n=== SUMMARY ===")

all_checks = []

for _, row in df.iterrows():
    all_checks.extend(check_bounds(row).values())

print(f"Total checks: {len(all_checks)}")
print(f"Passed: {sum(all_checks)}")
print(f"Failed: {len(all_checks) - sum(all_checks)}")


# Report failures
if not all(all_checks):
    print("\n=== FAILED CHECKS ===")

    for _, row in df.iterrows():
        for name, passed in check_bounds(row).items():
            if not passed:
                print(
                    f'{row["Family"]}, Seed {row["Seed"]}, '
                    f'Ratio {row["Ratio"]}: {name}'
                )
else:
    print("All bound consistency checks passed.")


# =====================================================================
# Part 3(d) and 3(e): MIPFocus and cut-generation runs
# (part3d_results.csv, part3e_results.csv; skipped if not run yet)

import os

MIPGAP = 1e-4   # Gurobi's default MIPGap: optimal values of two runs may differ by this much


def part3_checks(path):
    runs = pd.read_csv(path)
    runs["Model"] = runs["Formulation"].str.rstrip("+")           # CFL+ -> CFL, Track C+ -> Track C
    key = ["Family", "Seed", "Ratio", "Model"]
    optimal = runs[runs["Status"] == "optimal"]
    z_ip = optimal.groupby(key)["Objective"].min().rename("z_IP")
    runs = runs.join(z_ip, on=key)
    lp = runs.groupby(["Family", "Seed", "Ratio", "Formulation"])["LP bound"].first()

    results = []
    for _, row in runs.iterrows():
        name = (f'{row["Family"]}, Seed {row["Seed"]}, Ratio {row["Ratio"]}, '
                f'{row["Formulation"]}, {row["Run"]}')
        checks = {}
        if row["Status"] == "optimal":
            # every setting returns the same z*, and CFL / CFL+ share it
            checks["Same z* as all other runs"] = abs(row["Objective"] - row["z_IP"]) <= MIPGAP * abs(row["z_IP"])
            if pd.notna(row["Root bound"]):
                checks["LP bound <= Root bound"] = row["LP bound"] <= row["Root bound"] + TOL * abs(row["z_IP"])
                checks["Root bound <= z*_IP"] = row["Root bound"] <= row["z_IP"] + MIPGAP * abs(row["z_IP"])
        if pd.notna(row.get("Feasible")):
            checks["Reported solution feasible"] = bool(row["Feasible"])
        strong = row["Formulation"] if row["Formulation"].endswith("+") else row["Formulation"] + "+"
        if (row["Family"], row["Seed"], row["Ratio"], strong) in lp.index:
            checks["LP(weak) <= LP(strong)"] = (
                lp[(row["Family"], row["Seed"], row["Ratio"], row["Model"])]
                <= lp[(row["Family"], row["Seed"], row["Ratio"], strong)] + TOL)
        cuts = row["Cut classes"] if isinstance(row["Cut classes"], str) else ""
        if row["Run"] in ("Default", "MIPFocus=1", "MIPFocus=3"):
            checks["No cuts with Cuts=0"] = cuts == ""
        if row["Run"] == "ImpliedCuts=2":
            classes = {c.rsplit(": ", 1)[0] for c in cuts.split("; ") if c}
            checks["Only implied bound cuts"] = classes <= {"Implied bound"}
        results.append((name, checks, row["Status"]))
    return results


def part2_optimum_check(path):
    """z*_IP of Part 3 agrees with the integer optimum of Part 2(c)."""
    runs = pd.read_csv(path)
    out = []
    for csv_file, model, col in (("part2c_results.csv", "CFL", "Integer Optimum (z*_IP)"),
                                 ("part2c_extension_results.csv", "Track C", "Integer Optimum")):
        if not os.path.exists(csv_file):
            continue
        p2 = pd.read_csv(csv_file)
        for _, r in p2.iterrows():
            mine = runs[(runs.Family == r["Family"]) & (runs.Seed == r["Seed"]) & (runs.Ratio == r["Ratio"])
                        & (runs.Formulation.str.rstrip("+") == model) & (runs.Status == "optimal")]
            if len(mine):
                z = mine["Objective"].min()
                out.append((f'{r["Family"]}, Seed {r["Seed"]}, Ratio {r["Ratio"]}, {model}',
                            abs(z - r[col]) <= MIPGAP * abs(z)))
    return out


for path in ("part3d_results.csv", "part3e_results.csv"):
    if not os.path.exists(path):
        print(f"\n{path} not found: run {path.split('_')[0]}.py first")
        continue
    print(f"\n=== PART 3 CHECKS: {path} ===")
    results = part3_checks(path)
    flat = [(name, check, passed) for name, checks, _ in results for check, passed in checks.items()]
    failed = [(name, check) for name, check, passed in flat if not passed]
    for name, check in failed:
        print(f"  FAIL: {name}: {check}")
    p2 = part2_optimum_check(path)
    for name, passed in p2:
        if not passed:
            print(f"  FAIL: {name}: z*_IP differs from Part 2(c)")
    total = len(flat) + len(p2)
    n_failed = len(failed) + sum(not p for _, p in p2)
    print(f"Total checks: {total}")
    print(f"Passed: {total - n_failed}")
    print(f"Failed: {n_failed}")
    limit = [name for name, _, status in results if status != "optimal"]
    if limit:
        print(f"Runs stopped before optimality (excluded from the z* checks): {len(limit)}")
        for name in limit:
            print(f"  {name}")
