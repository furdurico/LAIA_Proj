"""Leitura das predições guardadas pela API e das labels publicadas em cada ronda.

Formato combinado com a API (docs/contracts.md, secção 3, log de predições): ficheiros
.parquet, .jsonl ou .csv em /data/predictions, uma linha por registo classificado, com as
colunas de entrada (src.config.ALLOWED) + `prediction`; opcionalmente `ts` e `model_version`.

Labels: ficheiros .parquet ou .csv com as colunas BTS de entrada e `ARR_DELAY` (ou já uma
coluna `label`); se existirem `CANCELLED`/`DIVERTED`, esses voos são excluídos.
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.config import ALLOWED, STR_COLS, delay_to_label, to_model_input

# Chave para juntar predições e labels: identifica um voo programado sem usar o nº do voo,
# que a API não recebe.
JOIN_KEY = ["FL_DATE", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME"]
PRED_ALIASES = ("prediction", "classification", "predicted_class")


def _files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(f for f in p.rglob("*") if f.suffix in {".parquet", ".jsonl", ".csv"})


def _read(f, columns=None, since=None):
    if f.suffix == ".parquet":
        names = pq.read_schema(f).names
        cols = [c for c in columns if c in names] if columns else None
        # filtro na leitura: com --since só se carregam os meses pedidos
        flt = [("FL_DATE", ">=", since)] if since and "FL_DATE" in names else None
        try:
            return pq.read_table(f, columns=cols, filters=flt).to_pandas()
        except (TypeError, ValueError, NotImplementedError):  # FL_DATE não é string
            return pq.read_table(f, columns=cols).to_pandas()
    if f.suffix == ".jsonl":
        df = pd.read_json(f, lines=True, dtype=False)
    else:
        df = pd.read_csv(f, low_memory=False)
    return df[[c for c in columns if c in df.columns]] if columns else df


def _count(f, since):
    if f.suffix != ".parquet":
        return None
    flt = [("FL_DATE", ">=", since)] if since else None
    try:
        return pq.read_table(f, columns=["FL_DATE"], filters=flt).num_rows
    except (TypeError, ValueError, NotImplementedError, KeyError, OSError):
        return None


def read_all(path, columns=None, since=None, max_rows=None):
    files = _files(path)
    if not files:
        return pd.DataFrame(), files
    frac = None
    if max_rows:
        counts = [_count(f, since) for f in files]
        if all(c is not None for c in counts) and sum(counts) > max_rows:
            frac = max_rows / sum(counts)

    def load(f):
        df = _read(f, columns, since)
        return df.sample(frac=frac, random_state=42) if frac and not df.empty else df

    return pd.concat((load(f) for f in files), ignore_index=True), files


def read_predictions(path):
    df, _ = read_all(path)
    if df.empty:
        return df
    col = next((c for c in PRED_ALIASES if c in df.columns), None)
    if col is None:
        raise ValueError(f"As predições em {path} não têm coluna {PRED_ALIASES}")
    out = to_model_input(df)
    out["prediction"] = df[col].astype(str).values
    for extra in ("ts", "model_version"):
        if extra in df.columns:
            out[extra] = df[extra].values
    return out


def read_labels(path, since=None, max_rows=None):
    """Devolve (colunas de entrada + `label`, timestamp do ficheiro de labels mais recente)."""
    cols = [*ALLOWED, "CANCELLED", "DIVERTED", "ARR_DELAY", "label"]
    df, files = read_all(path, columns=cols, since=since, max_rows=max_rows)
    if df.empty:
        return df, None
    for c in ("CANCELLED", "DIVERTED"):
        if c in df.columns:
            df = df[df[c].fillna(0) == 0]
    if "label" not in df.columns:
        df = df[df.ARR_DELAY.notna()]
        df = df.assign(label=delay_to_label(df.ARR_DELAY).values)
    out = to_model_input(df)
    out["label"] = df["label"].astype(str).values
    if since:
        out = out[out.FL_DATE >= since]
    return out.reset_index(drop=True), max(f.stat().st_mtime for f in files)


def _norm_key(df):
    k = df[JOIN_KEY].copy()
    for c in STR_COLS:
        if c in k.columns:
            k[c] = k[c].astype(str).str.strip().str.upper()
    k["FL_DATE"] = df["FL_DATE"].astype(str)
    return k


def join_predictions_labels(preds, labels):
    """Junta cada predição à label do mesmo voo. Voos repetidos na chave são descartados."""
    if preds.empty or labels.empty:
        return pd.DataFrame(columns=[*preds.columns, "label"])
    p = pd.concat([_norm_key(preds).add_prefix("k_"), preds], axis=1)
    p = p.drop_duplicates(subset=[f"k_{c}" for c in JOIN_KEY], keep="last")
    lab = _norm_key(labels).add_prefix("k_").assign(label=labels["label"].values)
    lab = lab.drop_duplicates(subset=[f"k_{c}" for c in JOIN_KEY], keep=False)
    m = p.merge(lab, on=[f"k_{c}" for c in JOIN_KEY], how="inner")
    return m.drop(columns=[c for c in m.columns if c.startswith("k_")])
