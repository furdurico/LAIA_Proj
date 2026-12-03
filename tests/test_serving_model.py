"""The API served with a real MLflow model on disk, laid out the way scripts/fetch_model.py
leaves it (model files + a VERSION file). Uses scripts/make_dummy_model.py, the same model
the CI bakes into the image."""

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.columns import CLASSES
from app.main import app

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("image") / "model"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_dummy_model.py"), str(out)], check=True
    )
    return out


def test_serves_model_from_model_path(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_dir))
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.setenv("PREDICTIONS_DIR", "/nonexistent")
    instances = [
        {"FL_DATE": "2025-05-15", "ORIGIN": "JFK", "DISTANCE": 2475},
        {"OP_UNIQUE_CARRIER": "NEW", "ORIGIN": "NEW_AIRPORT"},  # category never seen
        {},  # everything missing
        "garbage record",
    ]
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["model"] == "mlflow" and health["model_version"] == "0"

        r = client.post("/classify", json={"instances": instances})
        assert r.status_code == 200
        out = r.json()["classifications"]
        assert len(out) == len(instances) and set(out) <= set(CLASSES)


def test_model_uri_takes_precedence_over_model_path(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/nonexistent")
    monkeypatch.setenv("MODEL_URI", str(model_dir))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200


def test_no_model_means_503_never_a_fake_model(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/nonexistent")
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.delenv("ALLOW_FAKE_MODEL", raising=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/classify", json={"instances": [{}]}).status_code == 503


def test_unloadable_model_means_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_URI", str(tmp_path / "does-not-exist"))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
