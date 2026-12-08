import numpy as np
import pandas as pd

from src.features import FEATURES, FlightFeatures, build_occupancy


def _voos(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "FL_DATE",
            "OP_UNIQUE_CARRIER",
            "ORIGIN",
            "DEST",
            "CRS_DEP_TIME",
            "CRS_ARR_TIME",
            "DISTANCE",
        ],
    )


def _parquet(tmp_path, nome, rows):
    p = tmp_path / nome
    pd.DataFrame(rows, columns=["FL_DATE", "ORIGIN", "CRS_DEP_TIME"]).to_parquet(p)
    return p


def test_occupancy_uses_only_dates_before_split(tmp_path):
    # 2022-01-03 e 2022-01-10 são segundas. Duas partidas JFK às 08h em cada uma.
    treino = _parquet(
        tmp_path,
        "a.parquet",
        [
            ("2022-01-03", "JFK", 800),
            ("2022-01-03", "JFK", 815),
            ("2022-01-10", "JFK", 800),
            ("2022-01-10", "JFK", 830),
            ("2022-01-10", "JFK", 845),
        ],
    )
    # depois do split: não pode contar
    val = _parquet(tmp_path, "b.parquet", [("2023-07-03", "JFK", 800)] * 10)
    occ = build_occupancy([treino, val], before="2023-07-01")
    linha = occ[(occ.origin == "JFK") & (occ.dow == 0) & (occ.hour == 8)]
    assert len(linha) == 1
    assert linha.occupancy.iloc[0] == 2.5  # (2 + 3) / 2 dias


def test_occupancy_lookup_and_unknown_origin(tmp_path):
    treino = _parquet(tmp_path, "a.parquet", [("2022-01-03", "JFK", 800)] * 4)
    occ = build_occupancy([treino], before="2023-07-01")
    X = _voos(
        [
            ("2023-01-02", "AA", "JFK", "LAX", 805, 1100, 2475.0),  # segunda, 8h, JFK
            ("2023-01-02", "AA", "ZZZ", "LAX", 805, 1100, 2475.0),  # origem nunca vista
            (None, "AA", "JFK", "LAX", None, 1100, 2475.0),  # data e hora em falta
        ]
    )
    out = FlightFeatures(occupancy=occ).transform(X)
    assert list(out.columns) == FEATURES
    assert out.occupancy.iloc[0] == 4
    assert np.isnan(out.occupancy.iloc[1])
    assert np.isnan(out.occupancy.iloc[2])


def test_without_occupancy_table_still_works():
    X = _voos([("2023-07-04", "AA", "JFK", "LAX", 805, 1100, 2475.0)])
    out = FlightFeatures().transform(X)
    assert out.occupancy.iloc[0] == 0  # constante, para o HGB não rebentar com NaN total


def test_calendar_features():
    X = _voos(
        [
            ("2023-07-04", "AA", "JFK", "LAX", 805, 1100, 2475.0),  # feriado, terça
            ("2023-07-01", "AA", "JFK", "LAX", 805, 1100, 2475.0),  # sábado, 3 dias antes
            ("2023-07-10", "AA", "JFK", "LAX", 805, 1100, 2475.0),  # segunda, longe
            ("2030-12-25", "AA", "JFK", "LAX", 805, 1100, 2475.0),  # data futura
            (None, "AA", "JFK", "LAX", 805, 1100, 2475.0),
        ]
    )
    out = FlightFeatures().transform(X)
    assert list(out.holiday_dist.iloc[:4]) == [0, 3, 6, 0]
    assert list(out.is_weekend.iloc[:3]) == [0, 1, 0]
    assert np.isnan(out.holiday_dist.iloc[4]) and np.isnan(out.is_weekend.iloc[4])
