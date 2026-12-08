import json

import numpy as np
import pandas as pd
import pytest

from src.config import ALLOWED, to_model_input
from src.evaluation import classification_metrics, metrics_by_group
from src.features import FlightFeatures
from src.monitoring import evaluate as ev
from src.monitoring.drift import build_reference, feature_psi, psi
from src.monitoring.io import join_predictions_labels, read_labels, read_predictions
from src.monitoring.promotion_gate import gate
from tests.conftest import make_flights


def test_psi_zero_for_same_distribution_and_large_for_shift():
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)
    assert psi([0.9, 0.1], [0.1, 0.9]) > 0.25


def test_feature_psi_detects_shift_only_where_it_happens():
    ref_df = make_flights(2000, seed=1)
    feats = FlightFeatures().transform(to_model_input(ref_df))
    ref = build_reference(feats, ["on_time"] * len(feats))
    same = feature_psi(ref, FlightFeatures().transform(to_model_input(make_flights(2000, 2))))
    assert max(same.values()) < 0.1
    shifted = make_flights(2000, seed=3).assign(OP_UNIQUE_CARRIER="NEW", DISTANCE=5000.0)
    out = feature_psi(ref, FlightFeatures().transform(to_model_input(shifted)))
    assert out["carrier"] > 0.25 and out["distance"] > 0.25 and out["dep_hour"] < 0.1


def test_metrics_by_group_finds_the_bad_carrier():
    df = pd.DataFrame(
        {
            "OP_UNIQUE_CARRIER": ["AA"] * 4 + ["BB"] * 4,
            "label": ["on_time", "severe_delay"] * 4,
            "prediction": ["on_time", "severe_delay"] * 2 + ["severe_delay", "on_time"] * 2,
        }
    )
    tab = metrics_by_group(df, "OP_UNIQUE_CARRIER")
    assert tab.iloc[0].OP_UNIQUE_CARRIER == "BB" and tab.iloc[0].macro_f1 == 0
    assert classification_metrics(df.label, df.label)["macro_f1"] == 1


def _write_round(tmp_path, n=400):
    """Simula uma ronda: a API guardou as predições e mais tarde chegaram as labels."""
    fl = make_flights(n, seed=5)
    pred_dir, lab_dir = tmp_path / "pred", tmp_path / "labels"
    pred_dir.mkdir(), lab_dir.mkdir()
    preds = fl[ALLOWED].assign(
        prediction=np.where(fl.OP_UNIQUE_CARRIER == "WN", "on_time", "moderate_delay")
    )
    preds.to_json(pred_dir / "2025-05-15.jsonl", orient="records", lines=True)
    fl.sample(frac=1, random_state=0).to_csv(lab_dir / "round1.csv", index=False)
    return fl, pred_dir, lab_dir


def test_join_matches_each_prediction_to_its_flight(tmp_path):
    fl, pred_dir, lab_dir = _write_round(tmp_path)
    preds = read_predictions(pred_dir)
    labels, ts = read_labels(lab_dir)
    j = join_predictions_labels(preds, labels)
    # voos com chave repetida são descartados; os restantes têm a label certa
    assert len(j) > 0.9 * len(fl) and ts is not None


def test_evaluate_end_to_end_without_pushgateway(tmp_path):
    fl, pred_dir, lab_dir = _write_round(tmp_path)
    feats = FlightFeatures().transform(to_model_input(make_flights(2000, seed=1)))
    ref = build_reference(feats, ["on_time"] * 2000)
    ref["macro_f1_val"] = 0.9
    ref_path, out = tmp_path / "ref.json", tmp_path / "state" / "eval.json"
    ref_path.write_text(json.dumps(ref))
    args = [
        "--predictions",
        str(pred_dir),
        "--labels",
        str(lab_dir),
        "--reference",
        str(ref_path),
        "--out",
        str(out),
        "--min-samples",
        "10",
    ]
    ev.main(args)
    res = json.loads(out.read_text())
    assert res["n_labeled"] > 0 and "global" in res and "feature_psi" in res
    assert {"carrier", "origin"} == set(res["groups"])
    assert res["retrain"] is True  # macro-F1 muito abaixo dos 0,9 de validação
    # segunda avaliação no mesmo dia: o cooldown impede outro retreino
    ev.main(args)
    res2 = json.loads(out.read_text())
    assert res2["retrain"] is False and res2["retrain_blocked_by_cooldown"] is True


def test_decide_retrain_on_drift_only():
    res = {"feature_psi": {"carrier": 0.4, "distance": 0.01}}
    retrain, reasons, _ = ev.decide_retrain(res, {}, 0.05, 0.25, None, 7)
    assert retrain and "carrier" in reasons[0]


def test_seasonal_features_never_count_as_drift():
    # uma janela de poucos dias tem sempre PSI alto no mês e na distância a feriados (8 dez)
    res = {"n_predictions": 20000, "feature_psi": {"month": 8.4, "holiday_dist": 3.0}}
    retrain, reasons, _ = ev.decide_retrain(
        res, {}, 0.05, 0.25, None, 7, min_drift_predictions=5000
    )
    assert not retrain and reasons == []


def test_drift_needs_enough_predictions():
    # um só pedido do leaderboard (1000 voos) é uma fatia de horas de um dia
    res = {"n_predictions": 1000, "feature_psi": {"dep_hour": 2.0, "carrier": 0.4}}
    assert ev.drifted_features(res, 0.25, min_drift_predictions=5000) == []
    res["n_predictions"] = 6000
    assert ev.drifted_features(res, 0.25, min_drift_predictions=5000) == ["dep_hour", "carrier"]


def test_promotion_gate_rules():
    champ = {"macro_f1": 0.50, "f1_severe_delay": 0.40}
    assert gate({"macro_f1": 0.497, "f1_severe_delay": 0.39}, champ)[0]
    assert not gate({"macro_f1": 0.49, "f1_severe_delay": 0.40}, champ)[0]
    assert not gate({"macro_f1": 0.52, "f1_severe_delay": 0.37}, champ)[0]
    assert gate({"macro_f1": 0.1, "f1_severe_delay": 0.0}, None)[0]
