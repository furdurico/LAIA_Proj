"""Treino: lê os Parquet BTS, treina baseline + HGB, regista no MLflow e põe o alias staging.

Contrato com a infra (docs/contracts.md, secção 2):
  python -m src.train.train --config configs/train.yaml   (código de saída != 0 se falhar)
  variáveis: MLFLOW_TRACKING_URI, DATA_DIR, GIT_SHA, TRIGGER
  deixa outputs/run_info.json com run_id, model_version, macro_f1_val, promoted_to_staging
"""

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
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.config import ALLOWED, LABELS, STR_COLS, delay_to_label, to_model_input
from src.evaluation import classification_metrics
from src.features import CAT_FEATURES, FEATURES, FlightFeatures, build_occupancy
from src.monitoring.drift import build_reference

OUTPUTS = Path("outputs")
MAX_CATEGORIES = 250


def _read_month(f, cols):
    d = pd.read_parquet(f, columns=cols)
    d = d[(d.CANCELLED == 0) & (d.DIVERTED == 0) & d.ARR_DELAY.notna()]
    for c in STR_COLS:
        # category -> object: os valores repetidos partilham a mesma string em memória
        d[c] = d[c].astype("category").astype(object)
    return d


def data_version(files):
    """Hash dos Parquet usados (nome + tamanho): muda sempre que os dados mudam."""
    h = hashlib.sha1("".join(f"{f.name}:{f.stat().st_size}" for f in files).encode())
    return h.hexdigest()[:12]


def stratified_sample(X, y, frac, seed):
    """Amostra `frac` de cada mês, para a amostra manter a sazonalidade dos dados."""
    month = X.FL_DATE.str.slice(0, 7)
    idx = X.groupby(month, group_keys=False).sample(frac=frac, random_state=seed).index
    return X.loc[idx], y.loc[idx]


def load_data(data_dir, split_date, frac=None, seed=42, val_frac=None):
    """Lê mês a mês e já devolve (X_tr, y_tr, X_va, y_va, data_version).

    A amostra é tirada ao ler cada mês, por isso o pico de memória depende do tamanho da
    amostra e não dos 24 meses completos. Treino = voos antes de `split_date`.
    """
    files = sorted(Path(data_dir).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Sem ficheiros .parquet em {data_dir}")
    # só as colunas permitidas + as necessárias para filtrar e criar a label
    cols = ALLOWED + ["CANCELLED", "DIVERTED", "ARR_DELAY"]
    parts = {"tr": [], "va": []}
    for f in files:
        d = _read_month(f, cols)
        is_tr = d.FL_DATE < split_date
        for key, part, fr in (("tr", d[is_tr], frac), ("va", d[~is_tr], val_frac)):
            if fr and len(part):
                part = part.sample(frac=fr, random_state=seed)
            if len(part):
                parts[key].append((to_model_input(part), delay_to_label(part.ARR_DELAY)))
        del d
    if not parts["tr"] or not parts["va"]:
        raise ValueError("split_date deixa treino ou validação vazios")

    def cat(key):
        X = pd.concat([x for x, _ in parts[key]], ignore_index=True)
        y = pd.concat([y for _, y in parts[key]], ignore_index=True)
        return X, y

    (X_tr, y_tr), (X_va, y_va) = cat("tr"), cat("va")
    return X_tr, y_tr, X_va, y_va, data_version(files)


def build_pipeline(params, occupancy=None):
    n_cat = len(CAT_FEATURES)  # as features categóricas são as primeiras colunas
    enc = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                    min_frequency=params.get("min_frequency", 500),
                    # o HGB aceita no máximo 255 categorias por feature (com os dados todos
                    # há ~340 aeroportos de origem); as menos frequentes juntam-se numa só
                    max_categories=MAX_CATEGORIES,
                ),
                list(range(n_cat)),
            )
        ],
        remainder="passthrough",
    )
    clf = HistGradientBoostingClassifier(
        categorical_features=list(range(n_cat)),
        max_iter=params.get("max_iter", 100),
        learning_rate=params.get("learning_rate", 0.1),
        class_weight=params.get("class_weight"),
        random_state=params.get("seed", 42),
    )
    return Pipeline([("feat", FlightFeatures(occupancy=occupancy)), ("enc", enc), ("clf", clf)])


def main(config_path):
    cfg = yaml.safe_load(open(config_path))
    seed = cfg.get("seed", 42)
    git_sha = os.getenv("GIT_SHA", "local")
    trigger = os.getenv("TRIGGER", "manual")
    data_dir = os.getenv("DATA_DIR", "data/parquet")

    frac = cfg.get("sample_frac")  # null = usa todo o treino
    val_frac = cfg.get("val_sample_frac")  # null = valida em todos os meses de validação
    # split temporal: validação = meses mais recentes; amostra estratificada por mês
    X_tr, y_tr, X_va, y_va, dv = load_data(data_dir, cfg["split_date"], frac, seed, val_frac)

    # ocupação típica de cada aeroporto: só datas de treino, em todos os meses (não na
    # amostra), guardada dentro do modelo
    files = sorted(Path(data_dir).rglob("*.parquet"))
    occupancy = build_occupancy(files, cfg["split_date"])

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(cfg["experiment"])
    tags = {
        "git_sha": git_sha,
        "data_version": dv,
        "trigger": trigger,
        "config": Path(config_path).name,
    }
    data_params = {
        "split_date": cfg["split_date"],
        "sample_frac": frac,
        "val_sample_frac": val_frac,
        "seed": seed,
        "n_train": len(X_tr),
        "n_val": len(X_va),
        "features": ",".join(FEATURES),
        "occupancy_rows": len(occupancy),
    }

    with mlflow.start_run(run_name="baseline-majority"):
        mlflow.set_tags(tags)
        mlflow.log_params({"model": "majority", **data_params})
        base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        base_m = classification_metrics(y_va, base.predict(X_va))
        mlflow.log_metric("macro_f1_val", base_m["macro_f1"])

    params = cfg.get("model", {})
    pipe = build_pipeline({**params, "seed": seed}, occupancy)
    with mlflow.start_run(run_name="hgb") as run:
        mlflow.set_tags(tags)
        mlflow.log_params({"model": "HGB", **params, **data_params})
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_va)
        m = classification_metrics(y_va, pred)
        mlflow.log_metrics(
            {
                "macro_f1_val": m["macro_f1"],
                "baseline_macro_f1": base_m["macro_f1"],
                **{k: v for k, v in m.items() if k.startswith("f1_")},
            }
        )
        mlflow.log_dict(
            {"labels": LABELS, "matrix": confusion_matrix(y_va, pred, labels=LABELS).tolist()},
            "confusion_matrix.json",
        )

        # distribuição de referência para a monitorização (PSI); fica no run do modelo
        reference = build_reference(pipe.named_steps["feat"].transform(X_tr), pred)
        reference["macro_f1_val"] = m["macro_f1"]
        reference["occupancy"] = occupancy.to_dict(orient="list")
        mlflow.log_dict(reference, "reference/reference_stats.json")

        info = mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            signature=infer_signature(X_va.head(100), pred[:100]),
            input_example=X_va.head(5),
            registered_model_name=cfg["model_name"],
            code_paths=["src"],
        )
        version = int(info.registered_model_version)

        promoted = bool(m["macro_f1"] > base_m["macro_f1"])  # staging só se bater a baseline
        if promoted:
            MlflowClient().set_registered_model_alias(cfg["model_name"], "staging", version)

    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "reference_stats.json").write_text(json.dumps(reference))
    run_info = {
        "run_id": run.info.run_id,
        "model_version": version,
        "macro_f1_val": m["macro_f1"],
        "baseline_macro_f1": base_m["macro_f1"],
        "promoted_to_staging": promoted,
        "data_version": dv,
        "git_sha": git_sha,
    }
    (OUTPUTS / "run_info.json").write_text(json.dumps(run_info, indent=2))
    print(
        f"v{version} | macro-F1 {m['macro_f1']:.4f} vs baseline {base_m['macro_f1']:.4f}"
        f" | staging={promoted}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    main(ap.parse_args().config)
