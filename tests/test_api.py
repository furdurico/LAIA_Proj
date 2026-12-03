import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.columns import CLASSES, INPUT_COLUMNS
from app.main import app

SAMPLE = Path(__file__).parent / "fixtures" / "sample_request.json"


@pytest.fixture(scope="module")
def client():
    # The fake model is for tests only (ALLOW_FAKE_MODEL); the log goes nowhere here.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ALLOW_FAKE_MODEL", "1")
        mp.setenv("MODEL_PATH", "/nonexistent")
        mp.setenv("PREDICTIONS_DIR", "/nonexistent")
        with TestClient(app) as c:  # the context manager runs the lifespan (loads model)
            yield c


class Spy:
    """Predictor that records the DataFrame it receives."""

    name = "spy"
    version = "9"

    def predict(self, df):
        self.df = df
        return ["on_time"] * len(df)


def flight(**overrides):
    base = {
        "FL_DATE": "2025-05-15",
        "OP_UNIQUE_CARRIER": "TP",
        "ORIGIN": "JFK",
        "DEST": "LAX",
        "CRS_DEP_TIME": 1430,
        "CRS_ARR_TIME": 1810,
        "DISTANCE": 2475,
    }
    return {**base, **overrides}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert "git_sha" in body and "model_version" in body


def test_health_reports_version_and_git_sha(client, monkeypatch):
    monkeypatch.setattr(app.state, "predictor", Spy())
    monkeypatch.setenv("GIT_SHA", "abc1234")
    body = client.get("/health").json()
    assert body["model_version"] == "9" and body["git_sha"] == "abc1234"


def test_classify_count_and_valid_classes(client):
    instances = [flight(FL_DATE=f"2025-05-{d:02d}") for d in range(1, 8)]
    r = client.post("/classify", json={"instances": instances})
    assert r.status_code == 200
    out = r.json()["classifications"]
    assert len(out) == len(instances)
    assert set(out) <= set(CLASSES)


def test_classify_accepts_the_sample_request(client):
    r = client.post("/classify", json=json.loads(SAMPLE.read_text()))
    assert r.status_code == 200
    assert len(r.json()["classifications"]) == 3


def test_classify_preserves_order(client, monkeypatch):
    # Predictor whose output depends on each row's DISTANCE, so order is checkable.
    class Echo(Spy):
        def predict(self, df):
            return [CLASSES[int(d) % 3] for d in df["DISTANCE"]]

    monkeypatch.setattr(app.state, "predictor", Echo())
    order = (0, 1, 2, 2, 1, 0)
    r = client.post("/classify", json={"instances": [flight(DISTANCE=d) for d in order]})
    assert r.json()["classifications"] == [CLASSES[i] for i in order]


def test_422_not_json(client):
    r = client.post("/classify", content="not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"other": []},
        {"instances": "abc"},
        {"instances": {"FL_DATE": "2025-05-15"}},
        {"instances": None},
        {"instances": []},
        [flight()],
    ],
)
def test_422_bad_structure(client, body):
    r = client.post("/classify", json=body)
    assert r.status_code == 422
    assert r.json()["detail"][0]["msg"]


def test_422_batch_too_large(client, monkeypatch):
    monkeypatch.setenv("MAX_BATCH_SIZE", "3")
    r = client.post("/classify", json={"instances": [flight()] * 4})
    assert r.status_code == 422
    assert "maximum is 3" in r.json()["detail"][0]["msg"]
    assert client.post("/classify", json={"instances": [flight()] * 3}).status_code == 200


def test_bad_records_do_not_reject_batch(client):
    instances = [
        {},  # everything missing
        {"FL_DATE": "not-a-date", "DISTANCE": "far", "ORIGIN": 123},  # invalid values
        "not even an object",
        flight(OP_UNIQUE_CARRIER="ZZ", ORIGIN="XXX", DEST="QQQ"),  # never-seen categories
        flight(EXTRA_FIELD="ignored", ARR_DELAY=99),  # extra fields
        flight(),
    ]
    r = client.post("/classify", json={"instances": instances})
    assert r.status_code == 200
    assert len(r.json()["classifications"]) == len(instances)


def test_model_gets_contract_dtypes_and_nulls(client, monkeypatch):
    spy = Spy()
    monkeypatch.setattr(app.state, "predictor", spy)
    bad = {"FL_DATE": "nope", "DISTANCE": "x", "ORIGIN": "JFK"}
    # Forbidden (post-departure) fields must be dropped, not forwarded to the model.
    good = flight(ARR_DELAY=30, DEP_DELAY=10, CRS_DEP_TIME="1430")
    client.post("/classify", json={"instances": [bad, good]})

    df = spy.df
    assert list(df.columns) == list(INPUT_COLUMNS)
    # docs/contracts.md: strings (dates included) as object, numbers as float64
    assert [str(t) for t in df.dtypes] == ["object"] * 4 + ["float64"] * 3
    assert df.loc[0, "ORIGIN"] == "JFK"
    assert df.loc[0, ["FL_DATE", "DISTANCE"]].isna().all()
    assert df.loc[1, "FL_DATE"] == "2025-05-15"  # still an ISO string
    assert df.loc[1, "CRS_DEP_TIME"] == 1430.0  # numeric string accepted


def test_503_without_model(client, monkeypatch):
    monkeypatch.setattr(app.state, "predictor", None)
    assert client.get("/health").status_code == 503
    assert client.post("/classify", json={"instances": [flight()]}).status_code == 503


def test_500_if_model_returns_garbage(client, monkeypatch):
    class Bad(Spy):
        def predict(self, df):
            return ["banana"] * len(df)

    monkeypatch.setattr(app.state, "predictor", Bad())
    assert client.post("/classify", json={"instances": [flight()]}).status_code == 500


def test_metrics_count_predictions_by_class(client):
    def count(text):
        for line in text.splitlines():
            if line.startswith('predictions_total{class="on_time"}'):
                return float(line.split()[-1])
        raise AssertionError("predictions_total{class=on_time} not exposed")

    before = count(client.get("/metrics").text)
    client.post("/classify", json={"instances": [flight()] * 4})  # fake model: all on_time
    assert count(client.get("/metrics").text) == before + 4
    text = client.get("/metrics").text
    assert 'predictions_total{class="severe_delay"}' in text  # exists at 0
    assert "http_request_duration" in text  # from the instrumentator


def test_prediction_log_format(client, monkeypatch, tmp_path):
    from app.prediction_log import PredictionLog

    monkeypatch.setattr(app.state, "prediction_log", PredictionLog(tmp_path))
    monkeypatch.setattr(app.state, "predictor", Spy())
    client.post("/classify", json={"instances": [flight(), {"ORIGIN": "JFK"}]})

    (path,) = tmp_path.glob("*.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    # docs/monitoring.md, section 1: the 7 columns + prediction, ts and model_version
    assert set(rows[0]) == {*INPUT_COLUMNS, "prediction", "ts", "model_version"}
    assert rows[0]["FL_DATE"] == "2025-05-15" and rows[0]["prediction"] == "on_time"
    assert rows[0]["model_version"] == "9" and rows[0]["ts"].endswith("Z")
    assert rows[1]["FL_DATE"] is None  # invalid/missing values are logged as null


def test_prediction_log_failure_does_not_break_the_request(client, monkeypatch, tmp_path):
    from app.prediction_log import PredictionLog

    # A path that exists but is a file: opening <file>/x.jsonl raises OSError
    not_a_dir = tmp_path / "f"
    not_a_dir.write_text("x")
    monkeypatch.setattr(app.state, "prediction_log", PredictionLog(not_a_dir))
    assert client.post("/classify", json={"instances": [flight()]}).status_code == 200
