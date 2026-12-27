"""Compare travelcost with the R reference results. Usage: compare.py <data dir>"""

import sys
import warnings

import numpy as np
import pandas as pd

import travelcost as tc

folder = sys.argv[1]
d = pd.read_csv(f"{folder}/canada.csv")
ref = pd.read_csv(f"{folder}/r_reference.csv")
F = "quant ~ cost + inc + urban + ageindex + university"
out = []
for _, r in ref.iterrows():
    s = d[d.alt == r.alt]
    if r.sampling != "household":
        s = s[s.quant > 0]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m = tc.TravelCostModel(F, s, "cost", r.sampling, r.family).fit()
        except Exception as e:
            out.append((r.alt, r.sampling, r.family, r.source, r.coef, np.nan, r.ll, np.nan, None, repr(e)))
            continue
    out.append(
        (
            r.alt,
            r.sampling,
            r.family,
            r.source,
            r.coef,
            m.params["cost"],
            r.ll,
            m.loglike,
            m.alpha,
            "; ".join(str(x.message)[:45] for x in w),
        )
    )
t = pd.DataFrame(
    out, columns=["alt", "sampling", "family", "source", "r_coef", "coef", "r_ll", "ll", "alpha", "notes"]
)
t["d_ll"] = t.ll - t.r_ll
t["d_coef"] = (t.coef - t.r_coef).abs()
pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 20)
if __name__ == "__main__":
    print(len(t), "fits;", (t.d_ll.abs() < 1e-3).sum(), "agree on log-likelihood within 0.001")
    print(
        t.groupby(["sampling", "family", "source"]).agg(
            n=("ll", "size"), max_ll_gap=("d_ll", lambda x: x.abs().max()), max_coef_gap=("d_coef", "max")
        )
    )
    bad = t[~((t.d_ll.abs() < 1e-3) & (t.d_coef < 1e-3))]
    print("\nNot in full agreement:\n", bad.to_string())
    print(
        "\nWith notes:\n",
        t[t.notes != ""][["alt", "sampling", "family", "source", "coef", "alpha", "notes"]].to_string(),
    )
