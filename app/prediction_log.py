"""Append-only prediction log read by the monitoring (docs/monitoring.md, section 1)."""

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("flight_api")


class PredictionLog:
    """One JSON line per classified flight, one file per day (UTC): <dir>/YYYY-MM-DD.jsonl.

    Logging must never break inference: if the directory is missing or a write
    fails, the problem is logged and the request still succeeds.
    """

    def __init__(self, directory: Path):
        self._dir = directory
        self._lock = threading.Lock()
        self._warned = False

    def write(
        self, records: list[dict[str, Any]], predictions: list[str], model_version: str | None
    ) -> None:
        now = datetime.now(UTC)
        ts = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        lines = [
            json.dumps(
                {**rec, "prediction": pred, "ts": ts, "model_version": model_version},
                separators=(",", ":"),
            )
            for rec, pred in zip(records, predictions, strict=True)
        ]
        # The directory is a mounted volume; do not create it (it would hide a bad mount).
        if not self._dir.is_dir():
            self._warn(f"prediction log directory {self._dir} does not exist; not logging")
            return
        try:
            with self._lock, open(self._dir / f"{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as exc:
            self._warn(f"could not write the prediction log: {exc}")

    def _warn(self, msg: str) -> None:
        if not self._warned:  # once, not on every request
            logger.warning(msg)
            self._warned = True
