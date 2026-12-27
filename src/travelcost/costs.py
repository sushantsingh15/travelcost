"""Build the cost of one trip from survey answers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def travel_cost(
    distance_km,
    cost_per_km,
    travel_hours=0.0,
    hourly_wage=0.0,
    wage_share=1 / 3,
    fees=0.0,
    party_size=1.0,
    trip_share=1.0,
    round_trip=True,
):
    """Return the cost of one trip for one person.

    cost = trip_share * (km * cost_per_km / party_size
                         + hours * hourly_wage * wage_share) + fees

    Parameters
    ----------
    distance_km, travel_hours : one-way distance and one-way travel time.
        Both are doubled when ``round_trip`` is True.
    cost_per_km : running cost of the vehicle for one km.
    hourly_wage : wage of the visitor for one hour.
    wage_share : share of the wage used as the value of travel time. One third
        is a common choice in the literature, not a fact. Try other values.
    fees : entry fee and similar costs for one person.
    party_size : people who share the vehicle cost.
    trip_share : part of the trip that is due to this site (0 to 1). Use it for
        trips with more than one stop.

    Numbers, arrays and pandas Series all work. Missing values stay missing.
    """
    parts = {
        "distance_km": distance_km,
        "cost_per_km": cost_per_km,
        "travel_hours": travel_hours,
        "hourly_wage": hourly_wage,
        "wage_share": wage_share,
        "fees": fees,
    }
    for name, value in parts.items():
        if np.any(np.asarray(value, dtype=float) < 0):
            raise ValueError(f"{name} cannot be negative")
    if np.any(np.asarray(party_size, dtype=float) < 1):
        raise ValueError("party_size must be 1 or more")
    share = np.asarray(trip_share, dtype=float)
    if np.any((share < 0) | (share > 1)):
        raise ValueError("trip_share must be between 0 and 1")

    legs = 2.0 if round_trip else 1.0
    vehicle = legs * distance_km * cost_per_km / party_size
    time = legs * travel_hours * hourly_wage * wage_share
    total = trip_share * (vehicle + time) + fees
    if isinstance(total, pd.Series):
        total = total.rename("travel_cost")
    return total
