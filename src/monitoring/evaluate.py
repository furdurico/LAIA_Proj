"""Avaliação diária do modelo em produção (corre no monitor.yml, runner da VM2).

  python -m src.monitoring.evaluate --predictions /srv/laia/predictions/prod \
      --labels /srv/laia/labels --reference /srv/laia/state/reference_stats.json \
      --pushgateway localhost:9091 --out /srv/laia/state/eval.json

1. Drift das entradas (PSI por feature) e das predições: não precisa de labels.
2. Quando há labels: macro-F1 global, por companhia (OP_UNIQUE_CARRIER) e por aeroporto de
   origem (ORIGIN), com o nº de voos de cada grupo.
3. Publica as métricas no Pushgateway (job model_eval) e escreve um JSON com `retrain`.

`retrain` = queda global de macro-F1 > f1_drop face à validação, ou PSI > psi_threshold em
alguma feature; no máximo um retreino a cada `cooldown_days`.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.evaluation import classification_metrics, metrics_by_group
from src.features import FlightFeatures
from src.monitoring.drift import feature_psi, prediction_psi
from src.monitoring.io import join_predictions_labels, read_labels, read_predictions

GROUPS = {"carrier": "OP_UNIQUE_CARRIER", "origin": "ORIGIN"}
DAY = 86400


def load_reference(path, model_name, alias):
    """Lê a referência de um ficheiro; se não existir, vai buscá-la ao run do modelo no MLflow."""
    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    import mlflow
    from mlflow import MlflowClient

    mv = MlflowClient().get_model_version_by_alias(model_name, alias)
    ref = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/reference/reference_stats.json")
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(ref))
    return ref


def evaluate(preds, labels, reference, min_samples=200, featurizer=None):
    res = {"n_predictions": len(preds), "n_labeled": 0}
    if len(preds):
        feats = (featurizer or FlightFeatures()).transform(preds)
        res["feature_psi"] = feature_psi(reference, feats)
        res["prediction_psi"] = prediction_psi(reference, preds["prediction"])
        res["prediction_props"] = preds["prediction"].value_counts(normalize=True).to_dict()

    joined = join_predictions_labels(preds, labels)
    res["n_labeled"] = len(joined)
    if len(joined):
        res["global"] = classification_metrics(joined["label"], joined["prediction"])
        g = res["global"]["macro_f1"]
        res["groups"], res["degraded_groups"] = {}, []
        for name, col in GROUPS.items():
            tab = metrics_by_group(joined, col)
            res["groups"][name] = tab.to_dict(orient="records")
            # subgrupo com dados suficientes e 0,10 abaixo do global
            bad = tab[(tab.n >= min_samples) & (tab.macro_f1 < g - 0.10)]
            res["degraded_groups"] += [
                {"group": name, "value": r[col], "n": int(r.n), "macro_f1": float(r.macro_f1)}
                for _, r in bad.iterrows()
            ]
    return res


def decide_retrain(
    res, reference, f1_drop, psi_threshold, last_retrain_ts, cooldown_days, now=None
):
    now = now or time.time()
    reasons = []
    val_f1 = reference.get("macro_f1_val")
    if "global" in res and val_f1 is not None and res["global"]["macro_f1"] < val_f1 - f1_drop:
        reasons.append(
            f"macro-F1 {res['global']['macro_f1']:.3f} < validação {val_f1:.3f} " f"- {f1_drop}"
        )
    drifted = [f for f, v in res.get("feature_psi", {}).items() if v > psi_threshold]
    if drifted:
        reasons.append(f"PSI > {psi_threshold} em {', '.join(drifted)}")
    cooling = last_retrain_ts is not None and now - last_retrain_ts < cooldown_days * DAY
    return bool(reasons) and not cooling, reasons, cooling


def push_metrics(res, gateway, labels_ts):
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    reg = CollectorRegistry()
    f1 = Gauge("model_macro_f1", "macro-F1 em produção", ["scope"], registry=reg)
    f1_cls = Gauge("model_f1", "F1 por classe em produção", ["class"], registry=reg)
    by = {
        n: Gauge(f"model_macro_f1_by_{n}", f"macro-F1 por {c}", [n], registry=reg)
        for n, c in GROUPS.items()
    }
    cnt = {
        n: Gauge(f"model_eval_samples_by_{n}", f"voos com label por {c}", [n], registry=reg)
        for n, c in GROUPS.items()
    }
    psi_g = Gauge("feature_psi", "PSI por feature face ao treino", ["feature"], registry=reg)
    Gauge("prediction_psi", "PSI das classes previstas", registry=reg).set(
        res.get("prediction_psi") or 0
    )
    Gauge("model_eval_samples", "voos com label avaliados", registry=reg).set(res["n_labeled"])
    if labels_ts:
        Gauge(
            "labels_last_update_timestamp_seconds", "última atualização das labels", registry=reg
        ).set(labels_ts)
    Gauge(
        "model_eval_last_run_timestamp_seconds", "última avaliação", registry=reg
    ).set_to_current_time()

    if "global" in res:
        f1.labels(scope="global").set(res["global"]["macro_f1"])
        for k, v in res["global"].items():
            if k.startswith("f1_"):
                f1_cls.labels(**{"class": k[3:]}).set(v)
        for n, rows in res["groups"].items():
            col = GROUPS[n]
            for r in rows:
                by[n].labels(**{n: r[col]}).set(r["macro_f1"])
                cnt[n].labels(**{n: r[col]}).set(r["n"])
    for feat, v in res.get("feature_psi", {}).items():
        psi_g.labels(feature=feat).set(v)
    push_to_gateway(gateway, job="model_eval", registry=reg)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--reference", help="reference_stats.json (se não existir, vem do MLflow)")
    ap.add_argument("--model-name", default="flight-delay-classifier")
    ap.add_argument("--alias", default="production")
    ap.add_argument("--pushgateway", help="host:porta; sem isto não publica")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-samples", type=int, default=200)
    ap.add_argument("--f1-drop", type=float, default=0.05)
    ap.add_argument("--psi-threshold", type=float, default=0.25)
    ap.add_argument("--cooldown-days", type=float, default=7)
    a = ap.parse_args(argv)

    reference = load_reference(a.reference, a.model_name, a.alias)
    preds = read_predictions(a.predictions)
    labels, labels_ts = read_labels(a.labels)
    occ = reference.get("occupancy")
    featurizer = FlightFeatures(occupancy=pd.DataFrame(occ)) if occ else FlightFeatures()
    res = evaluate(preds, labels, reference, a.min_samples, featurizer)

    out = Path(a.out)
    prev = json.loads(out.read_text()) if out.exists() else {}
    last = prev.get("last_retrain_ts")
    retrain, reasons, cooling = decide_retrain(
        res, reference, a.f1_drop, a.psi_threshold, last, a.cooldown_days
    )
    now = time.time()
    res.update(
        {
            "timestamp": now,
            "labels_last_update": labels_ts,
            "retrain": retrain,
            "retrain_reasons": reasons,
            "retrain_blocked_by_cooldown": cooling and bool(reasons),
            "last_retrain_ts": now if retrain else last,
        }
    )
    if a.pushgateway:
        push_metrics(res, a.pushgateway, labels_ts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))

    g = res.get("global", {}).get("macro_f1")
    print(
        f"{res['n_predictions']} predições, {res['n_labeled']} com label"
        + (f", macro-F1 {g:.4f}" if g is not None else "")
        + f" | retrain={retrain} {reasons}"
    )


if __name__ == "__main__":
    main()
