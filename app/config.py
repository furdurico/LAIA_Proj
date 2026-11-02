import os

DEFAULT_MAX_BATCH_SIZE = 10_000


def max_batch_size() -> int:
    """Maximum number of instances per /classify request (env MAX_BATCH_SIZE).

    Read on every call (not at import) so it can be changed without reloading
    the module, e.g. in tests.
    """
    raw = os.environ.get("MAX_BATCH_SIZE")
    if raw is None or raw == "":
        return DEFAULT_MAX_BATCH_SIZE
    value = int(raw)
    if value < 1:
        raise ValueError("MAX_BATCH_SIZE must be >= 1")
    return value


def model_uri() -> str | None:
    """MLflow model URI (env MODEL_URI). Unset means: use the fake model."""
    return os.environ.get("MODEL_URI") or None
