"""Single source of truth for the raw BTS columns the API accepts.

Must match ALLOWED / INPUT_DTYPES in src/config.py (docs/contracts.md, section 1):
changing one obliges changing the other in the same PR. Validation, null-coercion
and the DataFrame handed to the model all derive from INPUT_COLUMNS.
"""

from enum import Enum


class Kind(str, Enum):
    DATE = "date"  # ISO date "YYYY-MM-DD"; delivered to the model as a string
    STR = "str"  # categorical / identifier (carrier, airport codes)
    NUM = "num"  # numeric (times as hhmm, distance); delivered as float64


# All columns are optional: missing/invalid values reach the model as null.
INPUT_COLUMNS: dict[str, Kind] = {
    "FL_DATE": Kind.DATE,
    "OP_UNIQUE_CARRIER": Kind.STR,
    "ORIGIN": Kind.STR,
    "DEST": Kind.STR,
    "CRS_DEP_TIME": Kind.NUM,
    "CRS_ARR_TIME": Kind.NUM,
    "DISTANCE": Kind.NUM,
}

CLASSES = ("on_time", "moderate_delay", "severe_delay")
