"""Contrato treino <-> API: o modelo guardado no MLflow aceita o pedido da API e devolve
uma das 3 classes por registo, pela mesma ordem, mesmo com categorias nunca vistas."""

import mlflow
import pytest
from mlflow.models import infer_signature

from src.config import ALLOWED, INPUT_DTYPES, LABELS, delay_to_label, to_model_input
from src.train.train import build_pipeline, stratified_sample
from tests.conftest import make_flights

PARAMS = {"max_iter": 20, "min_frequency": 1}


@pytest.fixture
def trained(flights):
    X, y = to_model_input(flights), delay_to_label(flights.ARR_DELAY)
    return build_pipeline(PARAMS).fit(X, y), X, y


def test_labels_follow_the_assignment_thresholds():
    y = delay_to_label([-5, 14.9, 15, 59.9, 60, 300])
    assert list(y) == [
        "on_time",
        "on_time",
        "moderate_delay",
        "moderate_delay",
        "severe_delay",
        "severe_delay",
    ]


def test_model_input_has_contract_columns_and_types(flights):
    X = to_model_input(flights)
    assert list(X.columns) == ALLOWED
    for c, t in INPUT_DTYPES.items():
        assert X[c].dtype == t, c


def test_pipeline_learns_something(trained):
    pipe, X, y = trained
    assert (pipe.predict(X) == y).mean() > 0.6


def test_pipeline_handles_unseen_and_missing(trained, api_request):
    pipe, _, _ = trained
    pred = pipe.predict(to_model_input(api_request))
    assert len(pred) == len(api_request)
    assert set(pred) <= set(LABELS)


def test_mlflow_pyfunc_accepts_api_request(trained, api_request, tmp_path):
    pipe, X, _ = trained
    path = tmp_path / "model"
    mlflow.sklearn.save_model(
        pipe,
        path,
        signature=infer_signature(X.head(50), pipe.predict(X.head(50))),
        input_example=X.head(3),
        code_paths=["src"],
    )
    model = mlflow.pyfunc.load_model(str(path))
    pred = list(model.predict(to_model_input(api_request)))
    assert len(pred) == len(api_request) and set(pred) <= set(LABELS)
    # a ordem tem de ser a do pedido
    single = [model.predict(to_model_input(api_request.iloc[[i]]))[0] for i in range(3)]
    assert pred == single


def test_stratified_sample_keeps_every_month(flights):
    X, y = to_model_input(flights), delay_to_label(flights.ARR_DELAY)
    Xs, ys = stratified_sample(X, y, 0.2, 42)
    assert set(Xs.FL_DATE.str[:7]) == set(X.FL_DATE.str[:7])
    assert len(Xs) == pytest.approx(0.2 * len(X), rel=0.1)
    assert (ys.index == Xs.index).all()


def test_load_data_splits_by_date_and_samples_only_train(tmp_path):
    from src.train.train import load_data

    fl = make_flights(2000, seed=7, start="2023-05-01")  # ~maio a agosto
    for m, part in fl.groupby(fl.FL_DATE.str[:7]):
        part.to_parquet(tmp_path / f"{m}.parquet", index=False)
    X_tr, y_tr, X_va, y_va, dv = load_data(tmp_path, "2023-07-01", frac=0.5, seed=1)
    assert (X_tr.FL_DATE < "2023-07-01").all() and (X_va.FL_DATE >= "2023-07-01").all()
    n_va = (fl.FL_DATE >= "2023-07-01").sum()
    assert len(X_va) == n_va  # a validação não é amostrada
    assert len(X_tr) == pytest.approx(0.5 * (len(fl) - n_va), rel=0.1)
    assert len(y_tr) == len(X_tr) and list(X_tr.columns) == ALLOWED and len(dv) == 12


def test_pipeline_handles_more_than_255_categories():
    """Com os dados todos há mais de 255 aeroportos; o HGB não aceita isso diretamente."""
    fl = make_flights(3000, seed=9)
    fl["ORIGIN"] = [f"A{i % 400:03d}" for i in range(len(fl))]
    pipe = build_pipeline({"max_iter": 5, "min_frequency": 1})
    pipe.fit(to_model_input(fl), delay_to_label(fl.ARR_DELAY))
