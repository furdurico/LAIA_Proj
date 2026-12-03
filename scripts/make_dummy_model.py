"""Cria um modelo falso em <pasta> para o CI construir e testar a imagem sem treino.

Uso: python scripts/make_dummy_model.py model/

Tem a mesma signature do modelo real (docs/contracts.md, secção 1) e é carregável
com mlflow.pyfunc, mas prevê sempre "on_time". Escreve também VERSION ("0").
"""

import argparse
import shutil
from pathlib import Path

import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier

LABELS = ["on_time", "moderate_delay", "severe_delay"]

# Mesmos nomes e tipos que o modelo recebe da API (src/config.py: INPUT_DTYPES)
EXAMPLE = pd.DataFrame(
    {
        "FL_DATE": ["2025-05-15"],
        "OP_UNIQUE_CARRIER": ["AA"],
        "ORIGIN": ["JFK"],
        "DEST": ["LAX"],
        "CRS_DEP_TIME": [1430.0],
        "CRS_ARR_TIME": [1810.0],
        "DISTANCE": [2475.0],
    }
)


def main(out: Path) -> None:
    # "on_time" é a classe maioritária, logo é a única que o modelo prevê
    y = ["on_time"] * 3 + ["moderate_delay", "severe_delay"]
    clf = DummyClassifier(strategy="most_frequent").fit(pd.concat([EXAMPLE] * len(y)), y)

    shutil.rmtree(out, ignore_errors=True)
    mlflow.sklearn.save_model(
        clf,
        str(out),
        signature=infer_signature(EXAMPLE, clf.predict(EXAMPLE)),
        input_example=EXAMPLE,
        # Evita a inferência lenta das dependências; a versão é a do ambiente atual
        pip_requirements=[f"scikit-learn=={sklearn.__version__}"],
    )
    (out / "VERSION").write_text("0")
    print(f"modelo falso em {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    main(ap.parse_args().out)
