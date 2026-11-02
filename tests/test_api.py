import pytest
from fastapi.testclient import TestClient

from app.columns import CLASSES
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # context manager runs the lifespan (loads model)
        yield c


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
    assert r.json()["model_loaded"] is True


def test_classify_count_and_valid_classes(client):
    instances = [flight(FL_DATE=f"2025-05-{d:02d}") for d in range(1, 8)]
    r = client.post("/classify", json={"instances": instances})
    assert r.status_code == 200
    out = r.json()["classifications"]
    assert len(out) == len(instances)
    assert set(out) <= set(CLASSES)


def test_classify_preserves_order(client, monkeypatch):
    # Predictor whose output depends on each row's DISTANCE, so order is checkable.
    class Echo:
        name = "echo"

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


def test_invalid_values_become_null(client, monkeypatch):
    seen = {}

    class Spy:
        name = "spy"

        def predict(self, df):
            seen["df"] = df
            return ["on_time"] * len(df)

    monkeypatch.setattr(app.state, "predictor", Spy())
    client.post("/classify", json={"instances": [{"FL_DATE": "nope", "DISTANCE": "x", "ORIGIN": "JFK"}]})
    row = seen["df"].iloc[0]
    assert row.isna()["FL_DATE"] and row.isna()["DISTANCE"] and row["ORIGIN"] == "JFK"
