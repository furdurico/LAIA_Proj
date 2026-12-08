import sys

import pandas as pd

from src.monitoring.io import read_labels
from src.monitoring.promotion_gate import _fresh_src


def _write_month(path, month, n):
    pd.DataFrame(
        {
            "FL_DATE": [f"2023-{month:02d}-{1 + i % 28:02d}" for i in range(n)],
            "OP_UNIQUE_CARRIER": ["AA", "DL", "UA"] * (n // 3) + ["AA"] * (n % 3),
            "ORIGIN": ["JFK", "ATL"] * (n // 2) + ["JFK"] * (n % 2),
            "DEST": ["MIA", "SEA"] * (n // 2) + ["MIA"] * (n % 2),
            "CRS_DEP_TIME": [900 + (i % 10) * 100 for i in range(n)],
            "CRS_ARR_TIME": [1200 + (i % 10) * 100 for i in range(n)],
            "DISTANCE": [500.0 + i % 100 for i in range(n)],
            "ARR_DELAY": [float(i % 90 - 10) for i in range(n)],
        }
    ).to_parquet(path / f"2023_{month:02d}.parquet")


def test_read_labels_samples_while_reading(tmp_path):
    for m in (7, 8, 9):
        _write_month(tmp_path, m, 3000)
    full, _ = read_labels(tmp_path, since="2023-07-01")
    sampled, _ = read_labels(tmp_path, since="2023-07-01", max_rows=900)
    again, _ = read_labels(tmp_path, since="2023-07-01", max_rows=900)
    assert len(full) == 9000
    assert 800 <= len(sampled) <= 1000
    assert sampled.equals(again)
    assert set(sampled.FL_DATE.str[5:7]) == {"07", "08", "09"}


def test_read_labels_without_limit_keeps_everything(tmp_path):
    _write_month(tmp_path, 7, 500)
    df, _ = read_labels(tmp_path, since="2023-07-01", max_rows=10_000)
    assert len(df) == 500


def test_fresh_src_removes_only_project_modules():
    import src.features  # noqa: F401  (importado de propósito: o teste confirma que _fresh_src o remove)

    assert "src.features" in sys.modules
    _fresh_src()
    assert "src" not in sys.modules
    assert "src.features" not in sys.modules
    assert "pandas" in sys.modules
