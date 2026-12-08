"""Prediction log and labels sent back by the leaderboard (docs/monitoring.md, sections 1-2).

Layout inside the predictions volume (/data/predictions = /srv/laia/predictions/prod):

    YYYY-MM-DD.jsonl              live traffic (and our own tools): read by the monitoring
    sandbox/YYYY-MM-DD.jsonl      mode "sandbox": kept out of the live monitoring
    sandbox/labels/YYYY-MM-DD.jsonl   labels of sandbox requests
    pending/<request_id>.json     a request waiting for its labels (POST /labels)

Labels of live requests go to the labels volume (/data/labels = /srv/laia/labels), the folder
src.monitoring.evaluate reads. Logging must never break inference: if a folder is missing or a
write fails, the problem is logged and /classify still answers.
"""

import hashlib
import json
import logging
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("flight_api")

SANDBOX = "sandbox"
PENDING_MAX_AGE_S = 14 * 86400  # labels of live requests arrive about a day later
_SAFE_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")


def _now() -> tuple[datetime, str]:
    now = datetime.now(UTC)
    return now, now.strftime("%Y-%m-%dT%H:%M:%SZ")


def _append(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [json.dumps(r, separators=(",", ":")) for r in rows]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def pending_name(request_id: str) -> str:
    """File name for a request id; ids that are not safe as file names are hashed."""
    if _SAFE_ID.fullmatch(request_id):
        return f"{request_id}.json"
    return hashlib.sha256(request_id.encode()).hexdigest() + ".json"


class PredictionLog:
    """One JSON line per classified flight, one file per day (UTC)."""

    def __init__(self, directory: Path):
        self.dir = directory
        self.lock = threading.Lock()
        self._warned: set[str] = set()
        self._last_cleanup = 0.0

    def write(
        self,
        records: list[dict[str, Any]],
        predictions: list[str],
        model_version: str | None,
        request_id: str | None = None,
        mode: str | None = None,
    ) -> None:
        now, ts = _now()
        extra = {k: v for k, v in (("request_id", request_id), ("mode", mode)) if v is not None}
        rows = [
            {**rec, "prediction": pred, "ts": ts, "model_version": model_version, **extra}
            for rec, pred in zip(records, predictions, strict=True)
        ]
        # The directory is a mounted volume; do not create it (it would hide a bad mount).
        if not self.dir.is_dir():
            self.warn(f"prediction log directory {self.dir} does not exist; not logging")
            return
        target = self.dir / SANDBOX if mode == SANDBOX else self.dir
        try:
            with self.lock:
                target.mkdir(exist_ok=True)
                _append(target / f"{now:%Y-%m-%d}.jsonl", rows)
                if request_id is not None:
                    self._save_pending(request_id, mode, model_version, ts, records, predictions)
        except OSError as exc:
            self.warn(f"could not write the prediction log: {exc}")

    # --- requests waiting for their labels -------------------------------------------------

    def _save_pending(self, request_id, mode, model_version, ts, records, predictions):
        pending = self.dir / "pending"
        pending.mkdir(exist_ok=True)
        doc = {
            "request_id": request_id,
            "mode": mode,
            "model_version": model_version,
            "ts": ts,
            "instances": records,
            "predictions": predictions,
        }
        (pending / pending_name(request_id)).write_text(json.dumps(doc), encoding="utf-8")
        self._cleanup(pending)

    def _cleanup(self, pending: Path) -> None:
        """Drop requests whose labels never came (at most once an hour)."""
        if time.time() - self._last_cleanup < 3600:
            return
        self._last_cleanup = time.time()
        limit = time.time() - PENDING_MAX_AGE_S
        for f in pending.glob("*.json"):
            try:
                if f.stat().st_mtime < limit:
                    f.unlink()
            except OSError:
                pass

    def load_pending(self, request_id: str) -> dict[str, Any] | None:
        path = self.dir / "pending" / pending_name(request_id)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def drop_pending(self, request_id: str) -> None:
        try:
            (self.dir / "pending" / pending_name(request_id)).unlink()
        except OSError:
            pass

    def warn(self, msg: str) -> None:
        if msg not in self._warned:  # once per problem, not on every request
            logger.warning(msg)
            self._warned.add(msg)


def macro_f1(truth: list[str], pred: list[str], classes: tuple[str, ...]) -> float | None:
    """Macro-F1 over the classes present in truth or pred (no sklearn needed in the API)."""
    present = [c for c in classes if c in truth or c in pred]
    if not present:
        return None
    scores = []
    for c in present:
        tp = sum(t == c and p == c for t, p in zip(truth, pred, strict=True))
        fp = sum(t != c and p == c for t, p in zip(truth, pred, strict=True))
        fn = sum(t == c and p != c for t, p in zip(truth, pred, strict=True))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(scores) / len(scores)


class LabelLog:
    """Writes the labels of POST /labels next to the request's instances and predictions."""

    def __init__(self, live_dir: Path, predictions: PredictionLog):
        self.live_dir = live_dir
        self.predictions = predictions

    def receive(
        self,
        request_id: str | None,
        mode: str | None,
        labels: list[Any],
        outcomes: list[Any] | None,
        classes: tuple[str, ...],
    ) -> dict[str, Any]:
        """Returns {"status", "n", "macro_f1"}; raises OSError if the labels cannot be stored."""
        if request_id is None:
            return {"status": "missing_request_id", "n": 0, "macro_f1": None}
        stored = self.predictions.load_pending(request_id)
        if stored is None:
            return {"status": "unknown_request_id", "n": 0, "macro_f1": None}

        instances, predicted = stored["instances"], stored["predictions"]
        n = min(len(instances), len(labels))
        status = "stored" if len(instances) == len(labels) else "length_mismatch"
        outcomes = outcomes or []
        mode = mode or stored.get("mode")
        now, ts = _now()
        rows = []
        for i in range(n):
            out = outcomes[i] if i < len(outcomes) and isinstance(outcomes[i], dict) else {}
            rows.append(
                {
                    **instances[i],
                    "label": str(labels[i]),
                    "ARR_DELAY": out.get("ARR_DELAY"),
                    "prediction": predicted[i],
                    "model_version": stored.get("model_version"),
                    "request_id": request_id,
                    "mode": mode,
                    "idx": i,
                    "predicted_ts": stored.get("ts"),
                    "received_ts": ts,
                }
            )

        volume = self.predictions.dir if mode == SANDBOX else self.live_dir
        if not volume.is_dir():  # a volume: a missing folder means a bad mount
            raise OSError(f"directory {volume} does not exist")
        target = volume / SANDBOX / "labels" if mode == SANDBOX else volume
        with self.predictions.lock:
            target.mkdir(parents=True, exist_ok=True)
            _append(target / f"{now:%Y-%m-%d}.jsonl", rows)
        self.predictions.drop_pending(request_id)

        f1 = macro_f1([r["label"] for r in rows], [r["prediction"] for r in rows], classes)
        return {"status": status, "n": n, "macro_f1": f1}
