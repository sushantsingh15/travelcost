"""Check the package against the original equations, one by one.

Each equation is typed in below in the form printed in the source and worked out
with 40 digits (mpmath). No code is shared with the package. Usage:
original_equations.py <folder with RecreationDemand.csv>

Printed forms are from Martinez-Espineira and Amoako-Tuffour (2005), eqs 1 to 7,
https://econwpa.ub.uni-muenchen.de/econ-wp/em/papers/0511/0511007.pdf, which
gives them for Shaw (1988), Grogger and Carson (1991) and Englin and Shonkwiler
(1995). On-site means and variances follow from those densities.
"""

import sys
import warnings

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.integrate import quad

import travelcost as tc
from travelcost.likelihood import loglike_terms, sample_mean

warnings.simplefilter("ignore")
mp.mp.dps = 40
G, F = mp.gamma, mp.factorial


def poisson(y, m, a):  # eq 1
    return mp.exp(-m) * m**y / F(y)


def negbin(y, m, a):  # eq 3
    r = 1 / a
    return G(r + y) / (G(r) * G(y + 1)) * (r / (r + m)) ** r * (m / (m + r)) ** y


def trunc_poisson(y, m, a):  # eq 4
    return poisson(y, m, a) / (1 - mp.exp(-m))


def trunc_negbin(y, m, a):  # eq 5, Grogger and Carson
    r = 1 / a
    top = G(y + r) / (G(y + 1) * G(r)) * (a * m) ** y * (1 + a * m) ** (-(y + r))
    return top / (1 - (1 + a * m) ** (-r))


def shaw(y, m, a):  # eq 6, Shaw 1988
    return mp.exp(-m) * m ** (y - 1) / F(y - 1)


def englin_shonkwiler(y, m, a):  # eq 7, with the factor y from the on-site law
    r = 1 / a
    return y * G(y + r) / (G(y + 1) * G(r)) * a**y * m ** (y - 1) * (1 + a * m) ** (-(y + r))


CASES = [
    ("Poisson (eq 1)", poisson, "household", "poisson"),
    ("Negative binomial (eq 3)", negbin, "household", "negbin"),
    ("Visitors-only Poisson (eq 4)", trunc_poisson, "truncated", "poisson"),
    ("Visitors-only neg. binomial (eq 5)", trunc_negbin, "truncated", "negbin"),
    ("On-site Poisson, Shaw 1988 (eq 6)", shaw, "onsite", "poisson"),
    ("On-site neg. binomial, one alpha (eq 7)", englin_shonkwiler, "onsite", "negbin"),
    ("On-site neg. binomial, Englin-Shonkwiler 1995", englin_shonkwiler, "onsite", "negbin1"),
]
YS = [1, 2, 3, 5, 10, 25, 60, 150]
MUS = [0.05, 0.5, 1.0, 3.0, 12.0, 40.0]
ALPHAS = [0.05, 0.5, 1.0, 3.0, 20.0]

print("A. Densities: largest gap in log-likelihood")
for name, eq, plan, fam in CASES:
    worst, n = 0.0, 0
    for m in MUS:
        for a in [None] if fam == "poisson" else ALPHAS:
            a_i = None if a is None else mp.mpf(a) / (mp.mpf(m) if fam == "negbin1" else 1)
            for y in ([0] if plan == "household" else []) + YS:
                want = mp.log(eq(mp.mpf(y), mp.mpf(m), a_i))
                got = loglike_terms(float(y), np.log(m), None if a is None else np.log(a), plan, fam)[0]
                worst, n = max(worst, abs(float(want) - float(got))), n + 1
    print(f"   {name:<47} {n:>4} points, gap {worst:.0e}")

print("B. The on-site law: y * f(y) / mu is what you get when the chance to be met is proportional to trips")
worst = 0.0
for m in (0.5, 3.0):
    for a in (0.5, 3.0):
        weights = [y * negbin(mp.mpf(y), mp.mpf(m), mp.mpf(a)) for y in range(1, 2500)]
        total = mp.fsum(weights)
        for y in (1, 2, 7, 20):
            worst = max(
                worst, abs(float(weights[y - 1] / total - englin_shonkwiler(mp.mpf(y), mp.mpf(m), mp.mpf(a))))
            )
print(f"   largest gap in probability {worst:.0e}")

print("C. Mean and variance of on-site trips")
gap_m = gap_v = 0.0
for m in (0.5, 3.0):
    for a in (0.5, 3.0):
        for fam, ai in (("negbin", a), ("negbin1", a / m)):
            p = [englin_shonkwiler(mp.mpf(y), mp.mpf(m), mp.mpf(ai)) for y in range(1, 2500)]
            mean = float(mp.fsum(y * q for y, q in enumerate(p, 1)))
            var = float(mp.fsum(y * y * q for y, q in enumerate(p, 1))) - mean**2
            book_mean = m + 1 + ai * m
            book_var = m * (1 + ai + ai * m + ai**2 * m)
            gap_m = max(
                gap_m,
                abs(mean - book_mean),
                abs(book_mean - float(sample_mean(np.log(m), np.log(a), "onsite", fam))),
            )
            gap_v = max(gap_v, abs(var - book_var))
print(f"   mean = mu + 1 + a mu: gap {gap_m:.0e};  variance = mu (1 + a + a mu + a^2 mu): gap {gap_v:.0e}")

print("D. Value of a trip on real data (Lake Somerville)")
d = pd.read_csv(f"{sys.argv[1]}/RecreationDemand.csv")
f = "trips ~ quality + ski + income + userfee + costC + costS + costH"
r = tc.TravelCostModel(f, d, "costS", "household").fit()
cs = r.consumer_surplus().per_trip


def visits_at(fee):
    return r.predict(d.assign(costS=d.costS + fee)).sum()


area = quad(visits_at, 0, 400, epsabs=1e-10, epsrel=1e-12, limit=200)[0]
print(f"   Hotelling and Clawson: add a fee, count the trips left, take the area = {area:.6f}")
print(
    f"   package: value per trip x trips = {cs * visits_at(0):.6f}  (gap {abs(area / (cs * visits_at(0)) - 1):.0e})"
)

print("E. Published fits on the same lake, visitors only (Martinez-Espineira and Hilbe 2008)")
v = d[d.trips > 0]
for name, plan, paper in (
    ("ZTNB", "truncated", (-0.078, -591.6, 12.90)),
    ("NBSTRAT", "onsite", (-0.072, -594.3, 13.88)),
):
    m = tc.TravelCostModel(f, v, "costS", plan).fit()
    print(
        f"   {name:<8} slope {m.params['costS']:.3f} / {paper[0]}   loglike {m.loglike:.1f} / {paper[1]}   value {m.consumer_surplus().per_trip:.2f} / {paper[2]:.2f}"
    )
try:
    m = tc.TravelCostModel(f, v, "costS", "onsite", "negbin1").fit()
    print(f"   1995 form: slope {m.params['costS']:.3f}  loglike {m.loglike:.1f}  {m.consumer_surplus()}")
except RuntimeError as error:
    print("   1995 form, no published fit:", error)

print("F. Zone method, worked example at ecosystemvaluation.org/travel_costs.htm")
z = tc.zonal_travel_cost([400] * 4, [1000, 2000, 4000, 8000], [0, 10.5, 21, 42])
fees = np.arange(0, 60, 10.0)
curve = z.visits(fees)
print(f"   line: {z.intercept:.1f} {z.slope:.3f} x cost   (page: 330 - 7.755 x cost)")
print(
    "   visits at fees 10 to 50:", curve[1:].round().astype(int).tolist(), "  (page: [954, 409, 129, 20, 0])"
)
page = np.array([1600, *curve[1:]])
print(
    f"   page's rough area, $10 steps from 1,600 visits: {10 * (page[1:] + page[:-1]).sum() / 2:.0f}   (page: about 23,000)"
)
print(
    f"   package's exact area: {z.surplus:.0f}, or {z.per_visit:.2f} per visit for {z.visits(0):.0f} expected visits"
)
