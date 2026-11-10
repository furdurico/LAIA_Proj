import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FlightFeatures(BaseEstimator, TransformerMixin):
    """Colunas raw do BTS -> features. Só usa campos conhecidos antes da partida."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = pd.to_datetime(X["FL_DATE"])
        return pd.DataFrame({
            "carrier": X["OP_UNIQUE_CARRIER"].astype(str).values,
            "origin": X["ORIGIN"].astype(str).values,
            "dest": X["DEST"].astype(str).values,
            "month": d.dt.month.values,
            "dow": d.dt.dayofweek.values,
            "dep_hour": ((pd.to_numeric(X["CRS_DEP_TIME"], errors="coerce") // 100) % 24).values,
            "distance": pd.to_numeric(X["DISTANCE"], errors="coerce").values,
        })