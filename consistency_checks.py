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
