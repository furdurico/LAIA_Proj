from src.config import ALLOWED, FORBIDDEN

def test_no_forbidden_columns():
    assert not set(ALLOWED) & set(FORBIDDEN)