"""Does the on-site correction work on real people?

Take the real visitors in each survey and sample them again, with a chance
proportional to their trips, as an interviewer at the site would. Then compare
the value per trip from the two corrected models, from a model that ignores the
problem, and from the full set of visitors. Usage: onsite_experiment.py <data dir>
"""

import sys
import warnings

import numpy as np
import pandas as pd

import travelcost as tc

folder = sys.argv[1]
RUNS, N = 40, 1500
canada = pd.read_csv(f"{folder}/canada.csv")
CF = "quant ~ cost + inc + urban + ageindex + university"
cases = [
    (
        "Lake Somerville",
        pd.read_csv(f"{folder}/RecreationDemand.csv"),
        "trips",
        "trips ~ quality + ski + income + userfee + costC + costS + costH",
        "costS",
        1.0,
    )
]
for a in ["beach", "camping", "fish", "hiking", "golf", "garden", "ski_down", "motor_land"]:
    cases.append((f"Canada: {a}", canada[canada.alt == a], "quant", CF, "cost", 100.0))
rng = np.random.default_rng(1)
rows = []


def slope(f, d, c, s, how="likelihood"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tc.TravelCostModel(f, d, c, s, "negbin", how).fit().params[c]


for name, d, y, f, c, unit in cases:
    v = d[d[y] > 0]
    full = slope(f, v, c, "truncated")
    fixed, weighted, naive = [], [], []
    for _ in range(RUNS):
        s = v.sample(N, replace=True, weights=v[y], random_state=rng)
        fixed.append(slope(f, s, c, "onsite"))
        weighted.append(slope(f, s, c, "onsite", "weights"))
        naive.append(slope(f, s, c, "truncated"))
    cs = lambda b: -unit / np.mean(b)
    rows.append((name, len(v), cs(full), cs(fixed), cs(weighted), cs(naive)))
t = pd.DataFrame(rows, columns=["case", "visitors", "all_visitors", "likelihood", "weights", "not_corrected"])
for m in ["likelihood", "weights", "not_corrected"]:
    t[f"{m}_err%"] = 100 * (t[m] / t.all_visitors - 1)
print(t.round(1).to_string(index=False))
print("\nMean absolute error, %:")
print(t.filter(like="err%").abs().mean().round(1).to_string())
