"""Verificação manual: carrega um modelo do registry e classifica um pedido como o da API.

uso:
  MLFLOW_TRACKING_URI=http://localhost:5000 python scripts/check_registry_model.py --alias staging
"""

import argparse
import sys
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import LABELS, to_model_input  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="flight-delay-classifier")
ap.add_argument("--alias", default="staging")
a = ap.parse_args()

m = mlflow.pyfunc.load_model(f"models:/{a.name}@{a.alias}")
req = pd.DataFrame(
    [
        {
            "FL_DATE": "2025-05-15",
            "OP_UNIQUE_CARRIER": "AA",
            "ORIGIN": "JFK",
            "DEST": "LAX",
            "CRS_DEP_TIME": 1430,
            "CRS_ARR_TIME": 1810,
            "DISTANCE": 2475,
        },
        # companhia e aeroporto nunca vistos, hora em falta
        {
            "FL_DATE": "2025-05-16",
            "OP_UNIQUE_CARRIER": "ZZ",
            "ORIGIN": "XXX",
            "DEST": "JFK",
            "CRS_DEP_TIME": None,
            "CRS_ARR_TIME": 1800,
            "DISTANCE": 900,
        },
    ]
)
pred = list(m.predict(to_model_input(req)))
print(pred)
assert len(pred) == len(req) and set(pred) <= set(LABELS), pred
