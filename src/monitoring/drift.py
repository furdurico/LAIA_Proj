"""Distribuição de referência (do treino) e PSI para detetar drift nas features e nas predições.

Convenção do PSI: < 0,1 estável; 0,1 a 0,25 moderado; > 0,25 mudança forte.
"""

import numpy as np
import pandas as pd

from src.features import CAT_FEATURES

EPS = 1e-4  # evita log(0) em categorias/bins vazios
TOP_K = 30  # categorias guardadas por feature categórica; o resto vai para "__other__"
N_BINS = 10
OTHER = "__other__"
MISSING = "__missing__"


def _cat_dist(s, categories):
    s = s.astype(object).where(s.notna(), MISSING).astype(str)
    s = s.where(s.isin(categories), OTHER)
    return s.value_counts(normalize=True).reindex([*categories, OTHER], fill_value=0.0)


def _num_dist(s, edges):
    s = pd.to_numeric(s, errors="coerce")
    counts, _ = np.histogram(s.dropna(), bins=edges)
    counts = np.append(counts, s.isna().sum())  # último "bin" = valores em falta
    total = counts.sum()
    return counts / total if total else counts.astype(float)


def build_reference(features, predictions=None):
    """Guarda, para cada feature, os bins/categorias e as proporções no conjunto de referência."""
    ref = {"features": {}}
    for col in features.columns:
        s = features[col]
        if col in CAT_FEATURES:
            cats = [c for c in s.astype(str).value_counts().index[:TOP_K] if c != OTHER]
            ref["features"][col] = {
                "type": "cat",
                "categories": cats,
                "props": _cat_dist(s, cats).tolist(),
            }
        else:
            x = pd.to_numeric(s, errors="coerce").dropna()
            edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1))) if len(x) else [0, 1]
            edges = [-np.inf, *edges[1:-1], np.inf] if len(edges) > 2 else [-np.inf, np.inf]
            ref["features"][col] = {
                "type": "num",
                "edges": [float(e) for e in edges],
                "props": _num_dist(s, edges).tolist(),
            }
    if predictions is not None:
        p = pd.Series(predictions).astype(str).value_counts(normalize=True)
        ref["prediction_props"] = {k: float(v) for k, v in p.items()}
    return ref


def psi(expected, actual):
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def feature_psi(reference, features):
    """PSI de cada feature do `reference` em relação a `features` (DataFrame já transformado)."""
    out = {}
    for col, r in reference["features"].items():
        if col not in features.columns or not len(features):
            continue
        if r["type"] == "cat":
            cur = _cat_dist(features[col], r["categories"])
        else:
            cur = _num_dist(features[col], r["edges"])
        out[col] = psi(r["props"], cur)
    return out


def prediction_psi(reference, predictions):
    ref = reference.get("prediction_props")
    if not ref or not len(predictions):
        return None
    labels = sorted(ref)
    cur = pd.Series(predictions).astype(str).value_counts(normalize=True)
    return psi([ref[k] for k in labels], [cur.get(k, 0.0) for k in labels])
