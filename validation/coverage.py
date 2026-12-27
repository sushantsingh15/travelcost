"""How often do the 95% intervals hold the true value? On-site data with a known answer.

Draws come straight from the on-site law: covariates are tilted by mu, and
trips - 1 is negative binomial with size 1/a + 1 and mean mu * (1 + a).
"""

import warnings

import numpy as np
import pandas as pd

import travelcost as tc

warnings.simplefilter("ignore")
rng = np.random.default_rng(11)
A, B, TRUE = 0.8, -0.03, 1 / 0.03
for n in (200, 400, 1500):
    hits = {}
    slopes = []
    for _ in range(1000):
        cost = rng.gamma(4, 1 / 0.13, n)
        inc = rng.normal(0.2, 1, n)
        mu = np.exp(1 + B * cost + 0.2 * inc)
        size = 1 / A + 1
        m = mu * (1 + A)
        y = 1 + rng.poisson(rng.gamma(size, m / size))
        d = pd.DataFrame({"y": y, "cost": cost, "inc": inc})
        for how in ("likelihood", "weights"):
            r = tc.TravelCostModel("y ~ cost + inc", d, "cost", "onsite", onsite_method=how).fit()
            if how == "likelihood":
                slopes.append(r.params["cost"])
            for method in ("fieller", "delta"):
                q = r.consumer_surplus(method=method)
                hits.setdefault((how, method), []).append(q.lower <= TRUE <= q.upper)
    print(
        n,
        "mean slope",
        round(np.mean(slopes), 5),
        {" ".join(k): round(float(np.mean(v)), 3) for k, v in hits.items()},
    )
