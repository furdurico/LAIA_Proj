"""Single source of truth for the raw BTS columns the API accepts.

To add/remove/rename an input column, edit INPUT_COLUMNS only: validation,
null-coercion and the DataFrame handed to the model all derive from it.
"""
from enum import Enum


class Kind(str, Enum):
    DATE = "date"  # ISO date "YYYY-MM-DD"
    STR = "str"  # categorical / identifier (carrier, airport codes)
    NUM = "num"  # numeric (times as hhmm, distance, ...)


# Provisional list: the final feature set is still being decided.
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
