"""A true on-site survey: visitors to the stork village of Zywkowo, Poland.

Data: Czajkowski, Giergiczny, Kronenberg and Englin (2019), replication package,
https://zenodo.org/records/25309700 (CC BY 4.0). Unzip it and pass the folder.
Needs h5py. Usage: onsite_survey.py <folder>

Checks: (1) our likelihood against the authors' own formula (tcm/LL_NB_es.m),
(2) our best fit against a separate search with that formula, (3) the authors'
Bayesian model, with their prior, against Tables 7 and 8 of the paper.
"""

import sys
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

import travelcost as tc
from travelcost.likelihood import loglike_terms

warnings.simplefilter("ignore")
NEEDED = ["ZYW", "TRIPS", "tc_km_old", "time", "HHinc_person", "Q16b", "VTTS_mnl", "VTTS_mxl"]
with h5py.File(f"{sys.argv[1]}/dataset_tcm.mat") as h:
    d = pd.DataFrame({c: np.array(h[c]).ravel().astype(float) for c in NEEDED})
d = d[d.ZYW == 1].copy()  # 581 visitors to Zywkowo, as in the paper
d["trips"] = d.TRIPS.clip(upper=20)  # the authors cap trips at 20
wage = d.HHinc_person / 160
wage = wage.fillna(wage.mean())
work = 1 - d.Q16b
d["none"] = d.tc_km_old * 2 / 1000  # 1,000 PLN, round trip
d["third_wage"] = (d.tc_km_old + work * d.time * wage / 3) * 2 / 1000
d["full_wage"] = (d.tc_km_old + work * d.time * wage) * 2 / 1000
d["own_mnl"] = (d.tc_km_old + d.time * d.VTTS_mnl) * 2 / 1000
d["own_mxl"] = (d.tc_km_old + d.time * d.VTTS_mxl) * 2 / 1000
print("visitors:", len(d), " trips:", d.trips.value_counts().sort_index().to_dict())


def authors(b, y, x):
    lam, alp = x @ b[:-1], np.exp(b[-1])
    return np.sum(
        np.log(y)
        + gammaln(1 / alp + y)
        + b[-1] * y
        + lam * (y - 1)
        + np.log(1 + alp * np.exp(lam)) * (-1 / alp - y)
        - gammaln(y + 1)
        - gammaln(1 / alp)
    )


y, x = d.trips.to_numpy(float), np.column_stack([np.ones(len(d)), d.none])
stored = np.array([-5.49664742590420, -2.56190354605034, 4.54057442976426])
gap = 0.0
for b in (stored, np.array([-1.0, -2.0, 0.5]), np.array([0.2, -5.0, -1.0])):
    gap = max(gap, abs(authors(b, y, x) - loglike_terms(y, x @ b[:2], b[2], "onsite")[0].sum()))
print(f"1. largest gap to the authors' formula: {gap:.1e}")

print("2. value per trip, PLN, for five ways to value travel time")
rows = []
for c in ["none", "third_wage", "full_wage", "own_mnl", "own_mxl"]:
    s = d.dropna(subset=[c])
    ys, xs = s.trips.to_numpy(float), np.column_stack([np.ones(len(s)), s[c]])
    ref = max(
        -minimize(
            lambda b: -authors(b, ys, xs),
            [-1 - a, -2, a],
            method="Nelder-Mead",
            options={"maxiter": 20000, "maxfev": 20000, "xatol": 1e-9, "fatol": 1e-10},
        ).fun
        for a in (0.0, 3.0, 8.0)
    )
    for how in ("likelihood", "weights"):
        r = tc.TravelCostModel(f"trips ~ {c}", s, c, "onsite", onsite_method=how).fit(se="robust")
        q = r.consumer_surplus()
        rows.append(
            (
                c,
                how,
                len(s),
                r.params[c],
                r.se[c],
                r.alpha,
                1000 * q.per_trip,
                1000 * q.lower,
                1000 * q.upper,
                r.loglike - ref if how == "likelihood" else np.nan,
            )
        )
print(
    pd.DataFrame(
        rows,
        columns=["time_value", "method", "n", "slope", "se", "alpha", "value", "lower", "upper", "ll_gap"],
    )
    .round(4)
    .to_string(index=False)
)


# Table 7 and 8 of the paper: constant, slope, log alpha, their standard errors, value per trip.
PAPER = {
    "none": (-5.4283, -6.0200, 4.5407, 1.0258, 1.7377, 1.0346, 166.09),
    "third_wage": (-5.4125, -5.4185, 4.5456, 1.0306, 1.5142, 1.0394, 184.54),
    "full_wage": (-5.4125, -3.9599, 4.5421, 1.0239, 1.1299, 1.0323, 252.50),
    "own_mnl": (-5.4361, -4.4318, 4.5476, 1.0262, 1.3449, 1.0351, 225.56),
    "own_mxl": (-5.4966, -2.5619, 4.5406, 1.0204, 0.9197, 1.0295, 389.42),
}
cov = np.array([[1.0413, -0.0419, -1.0459], [-0.0419, 0.8459, -0.0008], [-1.0459, -0.0008, 1.06]])
print("3. the authors' Bayesian model (normal prior, variance 10) with our likelihood")
rows = []
for c, paper in PAPER.items():
    xs = np.column_stack([np.ones(len(d)), d[c]])

    def log_post(b, xs=xs):
        return loglike_terms(y, xs @ b[:2], b[2], "onsite")[0].sum() - b @ b / 20

    scale = np.diag([1, paper[4] / 0.92, 1])
    chol = np.linalg.cholesky(scale @ cov @ scale + 1e-6 * np.eye(3))
    rng, b, keep = np.random.default_rng(1), np.array([-1.0, -1.0, 0.0]), []
    lp = log_post(b)
    for i in range(220000):
        new = b + 1.3 * chol @ rng.normal(size=3)
        lq = log_post(new)
        if np.log(rng.random()) < lq - lp:
            b, lp = new, lq
        if i >= 20000:
            keep.append(b)
    m, sd = np.mean(keep, 0), np.std(keep, 0)
    # As in the authors' script: the median of -1 / normal(mean, sd) draws.
    value = 1000 * np.median(-1 / rng.normal(m[1], sd[1], 1_000_000))
    rows.append((c, m[0], paper[0], m[1], paper[1], sd[1], paper[4], m[2], paper[2], value, paper[6]))
cols = ["model", "const", "paper", "slope", "paper", "sd", "paper", "log_alpha", "paper", "value", "paper"]
print(pd.DataFrame(rows, columns=cols).round(3).to_string(index=False))
