import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.config import ALLOWED, LABELS
from src.features import FlightFeatures

STR_COLS = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "FL_DATE"]


def _ler_mes(f, cols):
    d = pd.read_parquet(f, columns=cols)
    for c in STR_COLS:
        if c in d.columns:
            # category -> object: continua object, mas os valores repetidos
            # partilham a mesma string (8 bytes/linha em vez de ~60)
            d[c] = d[c].astype("category").astype(object)
    return d


def load_data(data_dir):
    files = sorted(Path(data_dir).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Sem ficheiros .parquet em {data_dir}")
    cols = ALLOWED + ["CANCELLED", "DIVERTED", "ARR_DELAY"]
    # ignore_index: evita rótulos de índice repetidos entre meses
    df = pd.concat((_ler_mes(f, cols) for f in files), ignore_index=True)
    # só voos não cancelados nem desviados e com atraso registado
    df = df[(df.CANCELLED == 0) & (df.DIVERTED == 0) & df.ARR_DELAY.notna()]
    y = pd.cut(df.ARR_DELAY, [-np.inf, 15, 60, np.inf], right=False,
               labels=LABELS).astype(str)
    X = df[ALLOWED].astype({
        "OP_UNIQUE_CARRIER": object, "ORIGIN": object, "DEST": object,
        "OP_CARRIER_FL_NUM": "int64", "CRS_DEP_TIME": "int64",
        "CRS_ARR_TIME": "int64", "CRS_ELAPSED_TIME": "float64",
        "DISTANCE": "float64",
    })
    h = hashlib.sha1("".join(f"{f.name}:{f.stat().st_size}" for f in files).encode())
    return X, y, h.hexdigest()[:12]


def build_pipeline(max_iter):
    enc = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                unknown_value=np.nan, min_frequency=500), [0, 1, 2])],
        remainder="passthrough")
    return Pipeline([
        ("feat", FlightFeatures()),
        ("enc", enc),
        ("clf", HistGradientBoostingClassifier(categorical_features=[0, 1, 2],
                                               max_iter=max_iter, random_state=42)),
    ])


def main(config_path):
    cfg = yaml.safe_load(open(config_path))
    data_dir = os.getenv("DATA_DIR", "data/parquet")
    git_sha = os.getenv("GIT_SHA", "local")
    trigger = os.getenv("TRIGGER", "manual")

    X, y, data_version = load_data(data_dir)
    tr = X.FL_DATE < cfg["split_date"]
    X_tr, y_tr, X_va, y_va = X[tr], y[tr], X[~tr], y[~tr]
    del X, y  # liberta a cópia completa; ficam só treino e validação
    if len(X_va) == 0 or len(X_tr) == 0:
        raise ValueError("split_date deixa treino ou validação vazios")
    frac = cfg.get("sample_frac")  # null = usa tudo; só amostra o treino
    if frac:
        idx = X_tr.sample(frac=frac, random_state=cfg.get("seed", 42)).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(cfg["experiment"])
    tags = {"git_sha": git_sha, "data_version": data_version, "trigger": trigger}

    with mlflow.start_run(run_name="baseline-majority"):
        mlflow.set_tags(tags)
        base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        base_f1 = f1_score(y_va, base.predict(X_va), average="macro")
        mlflow.log_metric("macro_f1_val", base_f1)

    pipe = build_pipeline(cfg["max_iter"])
    with mlflow.start_run(run_name="hgb") as run:
        mlflow.set_tags(tags)
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_va)
        macro_f1 = f1_score(y_va, pred, average="macro")
        mlflow.log_params({"model": "HGB", "max_iter": cfg["max_iter"],
                           "split_date": cfg["split_date"], "sample_frac": frac,
                           "n_train": len(X_tr), "n_val": len(X_va)})
        mlflow.log_metric("macro_f1_val", macro_f1)
        for lab, f in zip(pipe.classes_,
                          f1_score(y_va, pred, average=None, labels=pipe.classes_)):
            mlflow.log_metric(f"f1_{lab}", f)
        mlflow.log_dict({"labels": list(pipe.classes_),
                         "matrix": confusion_matrix(y_va, pred, labels=pipe.classes_).tolist()},
                        "confusion_matrix.json")
        info = mlflow.sklearn.log_model(
            pipe, artifact_path="model",
            signature=infer_signature(X_va.head(100), pred[:100]),
            input_example=X_va.head(5),
            registered_model_name=cfg["model_name"], code_paths=["src"])
        version = int(info.registered_model_version)

        promoted = bool(macro_f1 > base_f1)   # só vai para staging se bater o baseline
        if promoted:
            MlflowClient().set_registered_model_alias(cfg["model_name"], "staging", version)

    Path("outputs").mkdir(exist_ok=True)
    json.dump({"run_id": run.info.run_id, "model_version": version,
               "macro_f1_val": macro_f1, "baseline_macro_f1": base_f1,
               "promoted_to_staging": promoted},
              open("outputs/run_info.json", "w"), indent=2)
    print(f"v{version} | macro-F1 {macro_f1:.4f} vs baseline {base_f1:.4f} | staging={promoted}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    main(ap.parse_args().config)