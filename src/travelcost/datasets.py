"""Real survey data for examples and tests."""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
from pathlib import Path

import pandas as pd

_URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/AER/RecreationDemand.csv"
_SHA256 = "9b2ce45d287b70917f78f689949c0213abd208b054be73511bc81e6dd38c5572"


def load_somerville(cache_dir=None):
    """Boating trips to Lake Somerville, Texas, in 1980 (659 boat owners).

    Data of Sellar, Stoll and Chavas (1985), as used by Ozuna and Gomez (1995).
    The file is downloaded once from the Rdatasets project and its checksum is
    verified. It is not part of this package.

    Columns: trips, quality, ski, income (1,000 USD), userfee, costC (Lake
    Conroe), costS (Lake Somerville), costH (Lake Houston).
    """
    folder = Path(cache_dir or os.environ.get("TRAVELCOST_CACHE") or Path.home() / ".cache" / "travelcost")
    path = folder / "RecreationDemand.csv"
    raw = path.read_bytes() if path.exists() else None
    if raw is None or hashlib.sha256(raw).hexdigest() != _SHA256:
        with urllib.request.urlopen(_URL, timeout=60) as reply:
            raw = reply.read()
        if hashlib.sha256(raw).hexdigest() != _SHA256:
            raise RuntimeError("the downloaded file is not the expected one")
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return pd.read_csv(io.BytesIO(raw)).drop(columns="rownames")
