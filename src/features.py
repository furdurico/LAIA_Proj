import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURES = ["carrier", "origin", "dest", "month", "dow", "dep_hour", "arr_hour", "distance"]
CAT_FEATURES = ["carrier", "origin", "dest"]


def _hour(s):
    return ((pd.to_numeric(s, errors="coerce") // 100) % 24).values


class FlightFeatures(BaseEstimator, TransformerMixin):
    """Colunas raw do BTS -> features. Só usa campos conhecidos antes da partida.

    Valores em falta ou inválidos passam a NaN (o HistGradientBoosting trata-os) e
    categorias em falta passam a "UNK", para a inferência nunca falhar.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = pd.to_datetime(X["FL_DATE"], errors="coerce", format="%Y-%m-%d")

        def cat(c):
            return X[c].astype(object).where(X[c].notna(), "UNK").astype(str).values

        return pd.DataFrame(
            {
                "carrier": cat("OP_UNIQUE_CARRIER"),
                "origin": cat("ORIGIN"),
                "dest": cat("DEST"),
                "month": d.dt.month.values,
                "dow": d.dt.dayofweek.values,
                "dep_hour": _hour(X["CRS_DEP_TIME"]),
                "arr_hour": _hour(X["CRS_ARR_TIME"]),
                "distance": pd.to_numeric(X["DISTANCE"], errors="coerce").values,
            }
        )[FEATURES]
