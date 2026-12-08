import json

import numpy as np
import pandas as pd

from src.features import FlightFeatures
from src.monitoring.drift import build_reference, feature_psi


def _tabela_e_voos():
    rng = np.random.default_rng(0)
    origens = ["ATL", "JFK", "LAX", "ORD"]
    occ = pd.DataFrame(
        [
            (o, d, h, float(rng.integers(1, 40)))
            for o in origens
            for d in range(7)
            for h in range(5, 23)
        ],
        columns=["origin", "dow", "hour", "occupancy"],
    )
    n = 400
    datas = pd.to_datetime("2023-01-02") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
    X = pd.DataFrame(
        {
            "FL_DATE": datas.strftime("%Y-%m-%d"),
            "OP_UNIQUE_CARRIER": rng.choice(["AA", "DL"], n),
            "ORIGIN": rng.choice(origens, n),
            "DEST": rng.choice(["MIA", "SEA"], n),
            "CRS_DEP_TIME": rng.integers(5, 22, n) * 100 + 15,
            "CRS_ARR_TIME": rng.integers(6, 23, n) * 100,
            "DISTANCE": rng.uniform(200, 2500, n),
        }
    )
    return occ, X


def test_occupancy_nao_gera_falso_drift_quando_a_tabela_vem_da_referencia():
    occ, X = _tabela_e_voos()
    ref = build_reference(FlightFeatures(occupancy=occ).transform(X))
    ref["occupancy"] = occ.to_dict(orient="list")
    ref = json.loads(json.dumps(ref))

    com_tabela = FlightFeatures(occupancy=pd.DataFrame(ref["occupancy"])).transform(X)
    sem_tabela = FlightFeatures().transform(X)

    assert feature_psi(ref, com_tabela)["occupancy"] < 0.01
    assert feature_psi(ref, sem_tabela)["occupancy"] > 0.25
