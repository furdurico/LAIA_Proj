"""Métricas usadas no treino, na monitorização e no gate de promoção (uma só definição)."""

import pandas as pd
from sklearn.metrics import f1_score

from src.config import LABELS


def classification_metrics(y_true, y_pred):
    """macro-F1 e F1 por classe (das 3 classes do enunciado).

    O macro-F1 é a média sobre as classes que aparecem nas labels ou nas predições: num
    subgrupo sem nenhum `moderate_delay`, essa classe não conta como F1 = 0.
    """
    per_class = f1_score(y_true, y_pred, average=None, labels=LABELS, zero_division=0)
    present = [c for c in LABELS if c in set(y_true) | set(y_pred)]
    out = {
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)
        )
    }
    out.update({f"f1_{lab}": float(f) for lab, f in zip(LABELS, per_class, strict=False)})
    return out


def metrics_by_group(df, group_col, y_true="label", y_pred="prediction"):
    """macro-F1 e número de amostras por valor de `group_col` (companhia, aeroporto...)."""
    rows = []
    for g, part in df.groupby(group_col, observed=True, dropna=False):
        rows.append(
            {
                group_col: "UNK" if pd.isna(g) else str(g),
                "n": len(part),
                "macro_f1": classification_metrics(part[y_true], part[y_pred])["macro_f1"],
            }
        )
    return pd.DataFrame(rows, columns=[group_col, "n", "macro_f1"]).sort_values("macro_f1")
