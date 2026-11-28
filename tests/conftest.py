import numpy as np
import pandas as pd
import pytest

from src.config import LABELS


def make_flights(n=600, seed=0, start="2023-01-01"):
    """Voos sintéticos com as colunas BTS de entrada, ARR_DELAY e um sinal aprendível."""
    rng = np.random.default_rng(seed)
    dep = rng.integers(5, 23, n) * 100 + rng.integers(0, 60, n)
    carrier = rng.choice(["AA", "DL", "UA", "WN"], n)
    delay = rng.normal(0, 10, n) + (dep // 100 > 17) * 40 + (carrier == "WN") * 30
    return pd.DataFrame(
        {
            "FL_DATE": pd.date_range(start, periods=n, freq="h").strftime("%Y-%m-%d"),
            "OP_UNIQUE_CARRIER": carrier,
            "ORIGIN": rng.choice(["JFK", "LAX", "ORD", "ATL"], n),
            "DEST": rng.choice(["SFO", "BOS", "MIA", "SEA"], n),
            "CRS_DEP_TIME": dep.astype(float),
            "CRS_ARR_TIME": ((dep + 300) % 2400).astype(float),
            "DISTANCE": rng.uniform(200, 2500, n),
            "CANCELLED": 0,
            "DIVERTED": 0,
            "ARR_DELAY": delay,
        }
    )


@pytest.fixture
def flights():
    return make_flights()


@pytest.fixture
def api_request():
    """Pedido como a API o entrega ao modelo, incluindo categorias nunca vistas e nulos."""
    return pd.DataFrame(
        [
            {
                "FL_DATE": "2025-05-15",
                "OP_UNIQUE_CARRIER": "AA",
                "ORIGIN": "JFK",
                "DEST": "SFO",
                "CRS_DEP_TIME": 1430.0,
                "CRS_ARR_TIME": 1810.0,
                "DISTANCE": 2475.0,
            },
            {
                "FL_DATE": "2025-05-16",
                "OP_UNIQUE_CARRIER": "ZZ",
                "ORIGIN": "XXX",
                "DEST": "YYY",
                "CRS_DEP_TIME": 900.0,
                "CRS_ARR_TIME": 1200.0,
                "DISTANCE": 900.0,
            },
            {
                "FL_DATE": None,
                "OP_UNIQUE_CARRIER": None,
                "ORIGIN": "LAX",
                "DEST": None,
                "CRS_DEP_TIME": np.nan,
                "CRS_ARR_TIME": np.nan,
                "DISTANCE": np.nan,
            },
        ]
    )


__all__ = ["LABELS", "make_flights"]
