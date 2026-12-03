import math
from datetime import date
from typing import Any

import pandas as pd
from pydantic import BaseModel, field_validator

from app.columns import INPUT_COLUMNS, Kind
from app.config import max_batch_size


def _coerce(kind: Kind, value: Any) -> Any:
    """Return a clean value, or None if missing/invalid (never raises)."""
    if value is None:
        return None
    if kind is Kind.DATE:
        try:
            # Validated as a real date, delivered as an ISO string (the model's contract).
            return date.fromisoformat(value).isoformat() if isinstance(value, str) else None
        except ValueError:
            return None
    if kind is Kind.STR:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None
    # Kind.NUM: bool is an int subclass in Python, but True is not a distance.
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def clean_instance(raw: Any) -> dict[str, Any]:
    """Keep only known columns; missing/invalid -> None; extra fields dropped."""
    record = raw if isinstance(raw, dict) else {}
    return {col: _coerce(kind, record.get(col)) for col, kind in INPUT_COLUMNS.items()}


class ClassifyRequest(BaseModel):
    # Items are intentionally untyped: a bad record must not reject the batch.
    # Structure (list, non-empty, max size) is checked; contents are cleaned.
    instances: list[Any]

    @field_validator("instances")
    @classmethod
    def check_size_and_clean(cls, v: list[Any]) -> list[dict[str, Any]]:
        if not v:
            raise ValueError("'instances' must contain at least one flight record")
        limit = max_batch_size()
        if len(v) > limit:
            raise ValueError(f"'instances' has {len(v)} records; the maximum is {limit}")
        return [clean_instance(item) for item in v]

    def to_dataframe(self) -> pd.DataFrame:
        """Model input with the contract's dtypes: strings as object, numbers as float64."""
        df = pd.DataFrame(self.instances, columns=list(INPUT_COLUMNS))
        for col, kind in INPUT_COLUMNS.items():
            df[col] = df[col].astype("float64" if kind is Kind.NUM else object)
        return df


class ClassifyResponse(BaseModel):
    classifications: list[str]
