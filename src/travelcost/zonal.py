"""The original zone method of Hotelling (1947) and Clawson (1959).

Step 1. Put visitors in zones by where they live. For each zone take visits per
        1,000 people and the cost of a trip.
Step 2. Fit a line of the visit rate on the cost.
Step 3. Add a make-believe entry fee to the cost and work out the visits left.
        The visits at each fee are the demand curve of the site.
Step 4. The area under that curve is the value of the site to its visitors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class ZonalResults:
    """Fitted zone model. ``surplus`` covers the period of the visit counts."""

    intercept: float
    slope: float
    form: str
    population: np.ndarray
    cost: np.ndarray
    observed_visits: float

    def visits(self, fee=0.0):
        """Expected visits, all zones together, at an added entry fee."""
        fee = np.asarray(fee, dtype=float)
        line = self.intercept + self.slope * (self.cost + fee[..., None])
        rate = np.exp(line) if self.form == "semilog" else np.maximum(line, 0.0)
        total = (rate * self.population / 1000).sum(axis=-1)
        return float(total) if fee.ndim == 0 else total

    @property
    def choke_fee(self):
        """Fee at which visits end. There is none for the semilog form."""
        if self.form == "semilog":
            return np.inf
        return float(max(0.0, -self.intercept / self.slope - self.cost.min()))

    @property
    def surplus(self):
        """Exact area under the demand curve from a zero fee upward."""
        if self.form == "semilog":
            return self.visits(0.0) / -self.slope
        rate = np.maximum(self.intercept + self.slope * self.cost, 0.0)
        return float((rate**2 * self.population / 1000).sum() / (-2 * self.slope))

    @property
    def per_visit(self):
        """Surplus divided by the visits the model expects at a zero fee."""
        return self.surplus / self.visits(0.0)


def zonal_travel_cost(visits, population, cost, form="linear"):
    """Fit the zone method.

    visits, population, cost : one number for each zone. Include zones that sent
        no one, if they could have.
    form : ``"linear"`` for rate = a + b * cost, or ``"semilog"`` for
        log(rate) = a + b * cost. Rates are visits per 1,000 people.

    Results rest on a few zones, so there are no confidence intervals. Try both
    forms and other ways to draw the zones.
    """
    if form not in ("linear", "semilog"):
        raise ValueError("form must be 'linear' or 'semilog'")
    v, p, c = (np.asarray(a, dtype=float) for a in (visits, population, cost))
    if not (v.ndim == 1 and v.shape == p.shape == c.shape) or len(v) < 3:
        raise ValueError("give one-dimensional lists of equal length, with at least three zones")
    if not np.isfinite([v, p, c]).all() or (v < 0).any() or (p <= 0).any() or (c < 0).any():
        raise ValueError("visits and cost cannot be negative, and population must be above zero")
    if np.ptp(c) == 0:
        raise ValueError("the cost must differ between zones")
    rate = 1000 * v / p
    if form == "semilog":
        if (v == 0).any():
            raise ValueError("the semilog form cannot use a zone with zero visits")
        rate = np.log(rate)
    slope, intercept = np.polyfit(c, rate, 1)
    if slope >= 0:
        raise ValueError("visit rates do not fall as cost rises, so there is no value to work out")
    return ZonalResults(float(intercept), float(slope), form, p, c, float(v.sum()))
