"""Colunas e classes partilhadas entre treino, monitorização e API (docs/contracts.md, secção 1)."""

# Colunas de entrada do modelo: exatamente as que a API envia (app/columns.py).
# Mudar esta lista obriga a mudar app/columns.py na mesma PR.
ALLOWED = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "DISTANCE",
]

# Tipos entregues ao modelo (iguais no treino e na API, para a signature do MLflow aceitar).
INPUT_DTYPES = {
    "FL_DATE": object,  # string "AAAA-MM-DD"
    "OP_UNIQUE_CARRIER": object,
    "ORIGIN": object,
    "DEST": object,
    "CRS_DEP_TIME": "float64",  # hhmm
    "CRS_ARR_TIME": "float64",  # hhmm
    "DISTANCE": "float64",  # milhas
}
STR_COLS = [c for c, t in INPUT_DTYPES.items() if t is object]

# Só conhecidas depois da partida: nunca podem ser features (leakage).
FORBIDDEN = [
    "DEP_DELAY",
    "DEP_TIME",
    "TAXI_OUT",
    "WHEELS_OFF",
    "WHEELS_ON",
    "TAXI_IN",
    "ARR_TIME",
    "ARR_DELAY",
    "ACTUAL_ELAPSED_TIME",
    "AIR_TIME",
    "CARRIER_DELAY",
    "WEATHER_DELAY",
    "NAS_DELAY",
    "SECURITY_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "CANCELLED",
    "DIVERTED",
]

LABELS = ["on_time", "moderate_delay", "severe_delay"]
# Limites do enunciado: < 15 min, [15, 60), >= 60 min
LABEL_BINS = [15, 60]


def to_model_input(df):
    """Seleciona e converte as colunas de entrada para os tipos do contrato."""
    import pandas as pd

    out = pd.DataFrame(index=df.index)
    for c, t in INPUT_DTYPES.items():
        s = df[c] if c in df.columns else pd.Series(None, index=df.index, dtype=object)
        if t is object:
            if (
                c == "FL_DATE"
                and not pd.api.types.is_object_dtype(s)
                and not pd.api.types.is_string_dtype(s)
            ):
                s = pd.to_datetime(s, errors="coerce").dt.strftime("%Y-%m-%d")
            out[c] = s.astype(object).where(s.notna(), None)
        else:
            out[c] = pd.to_numeric(s, errors="coerce").astype(t)
    return out


def delay_to_label(arr_delay):
    """ARR_DELAY (minutos) -> classe de severidade."""
    import numpy as np
    import pandas as pd

    return pd.cut(arr_delay, [-np.inf, *LABEL_BINS, np.inf], right=False, labels=LABELS).astype(str)
