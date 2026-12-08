import os
from pathlib import Path

DEFAULT_MAX_BATCH_SIZE = 10_000
DEFAULT_MODEL_PATH = "/app/model"
DEFAULT_PREDICTIONS_DIR = "/data/predictions"
DEFAULT_LABELS_DIR = "/data/labels"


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
    """Optional MLflow model URI (env MODEL_URI), for development.

    When set it takes precedence over MODEL_PATH, e.g. models:/flight-delay-classifier@staging.
    """
    return os.environ.get("MODEL_URI") or None


def model_path() -> Path:
    """Folder with the model baked into the image (env MODEL_PATH, decision D4)."""
    return Path(os.environ.get("MODEL_PATH") or DEFAULT_MODEL_PATH)


def allow_fake_model() -> bool:
    """The always-'on_time' fake model is for tests only (env ALLOW_FAKE_MODEL=1).

    Off by default so production can never serve a fake model unnoticed.
    """
    return os.environ.get("ALLOW_FAKE_MODEL", "").lower() in {"1", "true", "yes"}


def predictions_dir() -> Path:
    """Where the prediction log is written (env PREDICTIONS_DIR, a volume on VM2)."""
    return Path(os.environ.get("PREDICTIONS_DIR") or DEFAULT_PREDICTIONS_DIR)


def labels_dir() -> Path:
    """Where labels of live requests are written (env LABELS_DIR, /srv/laia/labels on VM2).

    The folder the monitoring reads (src.monitoring.evaluate --labels).
    """
    return Path(os.environ.get("LABELS_DIR") or DEFAULT_LABELS_DIR)


def git_sha() -> str:
    """Commit the image was built from (build arg GIT_SHA), shown in /health."""
    return os.environ.get("GIT_SHA") or "unknown"
