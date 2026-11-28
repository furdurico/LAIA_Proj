import pandas as pd

from src.config import ALLOWED, FORBIDDEN, INPUT_DTYPES
from src.features import FlightFeatures


def test_no_forbidden_columns():
    assert not set(ALLOWED) & set(FORBIDDEN)


def test_dtypes_cover_exactly_the_allowed_columns():
    assert list(INPUT_DTYPES) == ALLOWED


def test_features_do_not_read_forbidden_columns(flights):
    """Se as features usassem uma coluna proibida, mudá-la mudaria o resultado."""
    X = flights[ALLOWED]
    base = FlightFeatures().transform(X)
    poisoned = X.assign(**{c: 9999 for c in FORBIDDEN})
    pd.testing.assert_frame_equal(base, FlightFeatures().transform(poisoned))


def test_features_only_need_allowed_columns(flights):
    FlightFeatures().transform(flights[ALLOWED])  # não pode dar KeyError
