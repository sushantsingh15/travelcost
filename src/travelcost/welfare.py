"""Value of one trip (consumer surplus) and its confidence interval."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class ConsumerSurplus:
    """Value of one trip to one visitor, in the money unit of the cost column.

    For a count model with a log link this is -1 / (cost coefficient).
    """

    per_trip: float
    lower: float
    upper: float
    level: float
    method: str

    def total(self, trips):
        """Return value, lower and upper bound for a number of trips.

        The range covers the uncertainty in the value of a trip only. The
        number of trips is taken as exact.
        """
        if trips < 0:
            raise ValueError("trips cannot be negative")
        return {
            "value": self.per_trip * trips,
            "lower": self.lower * trips,
            "upper": self.upper * trips,
        }

    def __str__(self):
        top = f"{self.upper:.2f}" if np.isfinite(self.upper) else "no upper limit"
        return (
            f"{self.per_trip:.2f} per trip "
            f"({self.level:.0%} interval {self.lower:.2f} to {top}, {self.method})"
        )


def surplus_interval(b, se, level, method, draws, seed):
    """Interval for -1/b when the estimate b is normal with standard error se."""
    z = norm.ppf(0.5 + level / 2)
    if method == "delta":
        cs, cs_se = -1.0 / b, se / b**2
        return cs - z * cs_se, cs + z * cs_se
    if method == "fieller":
        # Turn the ends of the interval for b into values. This needs the whole
        # interval for b to be below zero.
        if b + z * se >= 0:
            return -1.0 / (b - z * se), np.inf
        return -1.0 / (b - z * se), -1.0 / (b + z * se)
    if method == "krinsky-robb":
        sims = np.random.default_rng(seed).normal(b, se, draws)
        # A draw at or above zero means demand never falls: no upper limit.
        values = np.where(sims < 0, -1.0 / np.where(sims < 0, sims, -1.0), np.inf)
        ordered = np.sort(values)
        tail = (1 - level) / 2
        low = ordered[int(np.floor(tail * (draws - 1)))]
        high = ordered[int(np.ceil((1 - tail) * (draws - 1)))]
        return float(low), float(high)
    raise ValueError("method must be 'fieller', 'delta' or 'krinsky-robb'")
