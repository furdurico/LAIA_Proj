"""POST /labels and the request_id/mode handling of /classify (leaderboard contract)."""

import json

import pytest
from fastapi.testclient import TestClient

from app.columns import CLASSES
from app.main import app
from app.prediction_log import LabelLog, PredictionLog, pending_name


class Cycle:
    """Predictor that answers on_time, moderate_delay, severe_delay, on_time, ..."""

    name = "cycle"
    version = "3"

    def predict(self, df):
        return [CLASSES[i % 3] for i in range(len(df))]


def leaderboard_flight(**overrides):
    """One instance exactly as the leaderboard sends it (36 fields, some null)."""
    base = {
        "FL_DATE": "2024-01-08", "YEAR": 2024, "QUARTER": 1, "MONTH": 1, "DAY_OF_MONTH": 8,
        "DAY_OF_WEEK": 1, "OP_UNIQUE_CARRIER": "9E", "OP_CARRIER_AIRLINE_ID": 20363,
        "OP_CARRIER": "9E", "TAIL_NUM": None, "OP_CARRIER_FL_NUM": 4801,
        "ORIGIN_AIRPORT_ID": 12953, "ORIGIN_AIRPORT_SEQ_ID": 1295304,
        "ORIGIN_CITY_MARKET_ID": 31703, "ORIGIN": "LGA", "ORIGIN_CITY_NAME": "New York, NY",
        "ORIGIN_STATE_ABR": "NY", "ORIGIN_STATE_FIPS": 36, "ORIGIN_STATE_NM": "New York",
        "ORIGIN_WAC": 22, "DEST_AIRPORT_ID": 13871, "DEST_AIRPORT_SEQ_ID": 1387102,
        "DEST_CITY_MARKET_ID": 33316, "DEST": "OMA", "DEST_CITY_NAME": "Omaha, NE",
        "DEST_STATE_ABR": "NE", "DEST_STATE_FIPS": 31, "DEST_STATE_NM": "Nebraska",
        "DEST_WAC": 65, "CRS_DEP_TIME": 856, "DEP_TIME_BLK": "0800-0859", "CRS_ARR_TIME": 1135,
        "ARR_TIME_BLK": "1100-1159", "CRS_ELAPSED_TIME": 219.0, "DISTANCE": 1148.0,
        "DISTANCE_GROUP": 5,
    }  # fmt: skip
    return {**base, **overrides}


def classify_body(n, request_id, mode):
    flights = [leaderboard_flight(CRS_DEP_TIME=600 + i) for i in range(n)]
    return {"request_id": request_id, "mode": mode, "instances": flights}


def labels_body(request_id, mode, labels):
    outcomes = [{"ARR_DELAY": {"on_time": -5.0, "moderate_delay": 30.0}.get(x, 90.0)}
                for x in labels]  # fmt: skip
    return {"request_id": request_id, "mode": mode, "labels": labels, "outcomes": outcomes}


@pytest.fixture
def dirs(tmp_path):
    preds, labels = tmp_path / "predictions", tmp_path / "labels"
    preds.mkdir()
    labels.mkdir()
    return preds, labels


@pytest.fixture
def client(dirs, monkeypatch):
    monkeypatch.setenv("ALLOW_FAKE_MODEL", "1")
    monkeypatch.setenv("MODEL_PATH", "/nonexistent")
    with TestClient(app) as c:
        log = PredictionLog(dirs[0])
        monkeypatch.setattr(app.state, "predictor", Cycle())
        monkeypatch.setattr(app.state, "prediction_log", log)
        monkeypatch.setattr(app.state, "label_log", LabelLog(dirs[1], log))
        yield c


def read_jsonl(folder):
    return [json.loads(line) for f in sorted(folder.glob("*.jsonl")) for line in f.open()]


def metric(client, name):
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(name):
            return float(line.split()[-1])
    return None


def test_live_request_then_labels_end_to_end(client, dirs):
    preds, labels = dirs
    r = client.post("/classify", json=classify_body(4, "req-1", "live"))
    assert r.status_code == 200 and len(r.json()["classifications"]) == 4

    logged = read_jsonl(preds)
    assert len(logged) == 4 and {x["request_id"] for x in logged} == {"req-1"}
    assert logged[0]["mode"] == "live" and (preds / "pending" / "req-1.json").exists()

    truth = ["on_time", "on_time", "severe_delay", "moderate_delay"]
    r = client.post("/labels", json=labels_body("req-1", "live", truth))
    assert r.status_code == 200
    assert r.json() == {"status": "received", "detail": "stored", "n": 4}

    rows = read_jsonl(labels)
    assert [x["label"] for x in rows] == truth
    assert [x["prediction"] for x in rows] == [*CLASSES, "on_time"]  # what Cycle predicted
    assert rows[0]["FL_DATE"] == "2024-01-08" and rows[0]["ORIGIN"] == "LGA"
    assert rows[2]["ARR_DELAY"] == 90.0 and rows[3]["idx"] == 3
    assert not (preds / "pending" / "req-1.json").exists()  # consumed
    assert metric(client, 'labels_batch_macro_f1{mode="live"}') is not None


def test_labels_are_read_by_the_monitoring(client, dirs):
    """The files the API writes are the ones src.monitoring.evaluate reads and joins."""
    from src.monitoring.io import join_predictions_labels, read_labels, read_predictions

    preds, labels = dirs
    client.post("/classify", json=classify_body(6, "req-2", "live"))
    truth = ["on_time"] * 6
    client.post("/labels", json=labels_body("req-2", "live", truth))

    p = read_predictions(preds)
    lab, _ = read_labels(labels)
    joined = join_predictions_labels(p, lab)
    assert len(joined) == 6 and list(joined["label"]) == truth


def test_sandbox_stays_out_of_the_live_monitoring(client, dirs):
    preds, labels = dirs
    before = metric(client, 'predictions_total{class="on_time"}')
    client.post("/classify", json=classify_body(3, "sb-1", "sandbox"))
    assert metric(client, 'predictions_total{class="on_time"}') == before  # not counted

    assert read_jsonl(preds) == []  # nothing in the live log
    assert len(read_jsonl(preds / "sandbox")) == 3

    r = client.post("/labels", json=labels_body("sb-1", "sandbox", ["on_time"] * 3))
    assert r.json()["detail"] == "stored"
    assert read_jsonl(labels) == []  # not in the monitoring's labels folder
    assert len(read_jsonl(preds / "sandbox" / "labels")) == 3


def test_smoke_test_header_is_not_logged_nor_counted(client, dirs):
    before = metric(client, 'predictions_total{class="on_time"}')
    r = client.post(
        "/classify",
        json=classify_body(2, "smoke", None),
        headers={"X-Smoke-Test": "deploy"},
    )
    assert r.status_code == 200 and len(r.json()["classifications"]) == 2
    assert metric(client, 'predictions_total{class="on_time"}') == before
    assert not any(dirs[0].rglob("*.json*"))


def test_unknown_request_id_is_acknowledged(client):
    r = client.post("/labels", json=labels_body("never-seen", "live", ["on_time"]))
    assert r.status_code == 200 and r.json()["detail"] == "unknown_request_id"


def test_labels_without_labels_field_is_422(client):
    assert client.post("/labels", json={"request_id": "x"}).status_code == 422


def test_length_mismatch_stores_what_matches(client, dirs):
    client.post("/classify", json=classify_body(3, "req-3", "live"))
    r = client.post("/labels", json=labels_body("req-3", "live", ["on_time"] * 2))
    assert r.json() == {"status": "received", "detail": "length_mismatch", "n": 2}
    assert len(read_jsonl(dirs[1])) == 2


def test_labels_folder_missing_is_503_and_kept_for_retry(client, dirs, monkeypatch):
    preds, _ = dirs
    monkeypatch.setattr(
        app.state, "label_log", LabelLog(preds.parent / "missing", app.state.prediction_log)
    )
    client.post("/classify", json=classify_body(2, "req-4", "live"))
    r = client.post("/labels", json=labels_body("req-4", "live", ["on_time"] * 2))
    assert r.status_code == 503
    assert (preds / "pending" / "req-4.json").exists()  # the retry can still find it


def test_request_id_is_never_used_as_a_path(client, dirs):
    evil = "../../etc/passwd"
    client.post("/classify", json=classify_body(1, evil, "live"))
    (f,) = (dirs[0] / "pending").glob("*.json")
    assert f.name == pending_name(evil) and "/" not in f.name and ".." not in f.name
    r = client.post("/labels", json=labels_body(evil, "live", ["on_time"]))
    assert r.json()["detail"] == "stored"


def test_without_request_id_works_as_before(client, dirs):
    r = client.post("/classify", json={"instances": [leaderboard_flight()]})
    assert r.status_code == 200
    (row,) = read_jsonl(dirs[0])
    assert "request_id" not in row and "mode" not in row
    assert not (dirs[0] / "pending").exists()
