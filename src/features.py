import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, TransformerMixin

FEATURES = [
    "carrier",
    "origin",
    "dest",
    "month",
    "dow",
    "dep_hour",
    "arr_hour",
    "distance",
    "is_weekend",
    "holiday_dist",
    "occupancy",
]
CAT_FEATURES = ["carrier", "origin", "dest"]

# Feriados federais dos EUA (a regra de cada ano é calculada, por isso cobre datas futuras).
_HOLIDAYS = (
    USFederalHolidayCalendar()
    .holidays(start="2015-01-01", end="2040-12-31")
    .to_numpy()
    .astype("datetime64[D]")
)


def _hour(s):
    return ((pd.to_numeric(s, errors="coerce") // 100) % 24).values


def _holiday_dist(d):
    """Dias até ao feriado federal mais próximo (antes ou depois), limitado a 7."""
    days = d.to_numpy().astype("datetime64[D]")
    nat = np.isnat(days)
    safe = np.where(nat, _HOLIDAYS[0], days)
    i = np.searchsorted(_HOLIDAYS, safe)
    prev = _HOLIDAYS[np.clip(i - 1, 0, len(_HOLIDAYS) - 1)]
    nxt = _HOLIDAYS[np.clip(i, 0, len(_HOLIDAYS) - 1)]
    dist = np.minimum((safe - prev).astype(float), (nxt - safe).astype(float))
    return np.where(nat, np.nan, np.minimum(np.abs(dist), 7))


def build_occupancy(files, before):
    """Ocupação típica de cada aeroporto: média de voos programados na mesma hora de partida.

    Chave: (origem, dia da semana, hora de partida). Usa só horários (FL_DATE, ORIGIN,
    CRS_DEP_TIME), que existem antes da partida, e só datas < `before` (o split_date),
    por isso não vê a validação. Não filtra cancelados: o voo estava programado.
    A média é sobre os dias em que há pelo menos um voo nessa hora, que é a situação de
    quem pede uma previsão (o voo existe).
    """
    parts = []
    for f in files:
        d = pd.read_parquet(f, columns=["FL_DATE", "ORIGIN", "CRS_DEP_TIME"])
        d = d[d["FL_DATE"] < before]
        if d.empty:
            continue
        g = pd.DataFrame(
            {
                "date": d["FL_DATE"].astype(object).to_numpy(),
                "origin": d["ORIGIN"].astype(object).to_numpy(),
                "hour": _hour(d["CRS_DEP_TIME"]),
            }
        ).dropna()
        g["hour"] = g["hour"].astype(int)
        parts.append(g.groupby(["date", "origin", "hour"]).size().rename("n").reset_index())
    if not parts:
        raise ValueError("build_occupancy: sem voos anteriores a " + str(before))
    daily = pd.concat(parts, ignore_index=True)
    daily["dow"] = pd.to_datetime(daily["date"], format="%Y-%m-%d").dt.dayofweek.astype(int)
    occ = daily.groupby(["origin", "dow", "hour"], as_index=False)["n"].mean()
    occ = occ.rename(columns={"n": "occupancy"})
    return occ.astype({"origin": object, "dow": int, "hour": int, "occupancy": float})


class FlightFeatures(BaseEstimator, TransformerMixin):
    """Colunas raw do BTS -> features. Só usa campos conhecidos antes da partida.

    Valores em falta ou inválidos passam a NaN (o HistGradientBoosting trata-os) e
    categorias em falta passam a "UNK", para a inferência nunca falhar.

    `occupancy` é a tabela de build_occupancy (calculada no treino e guardada no modelo);
    sem ela a feature é 0 (constante); para uma origem nunca vista fica NaN.
    """

    def __init__(self, occupancy=None):
        self.occupancy = occupancy

    def fit(self, X, y=None):
        return self

    def _occupancy(self, origin, dow, hour):
        if self.occupancy is None:
            # sem tabela a coluna é constante: o HGB rebenta com colunas inteiras a NaN
            return np.zeros(len(origin))
        key = pd.DataFrame(
            {
                "origin": origin,
                "dow": np.nan_to_num(dow, nan=-1).astype(int),
                "hour": np.nan_to_num(hour, nan=-1).astype(int),
            }
        )
        merged = key.merge(self.occupancy, on=["origin", "dow", "hour"], how="left")
        return merged["occupancy"].to_numpy(dtype=float)

    def transform(self, X):
        d = pd.to_datetime(X["FL_DATE"], errors="coerce", format="%Y-%m-%d")

        def cat(c):
            return X[c].astype(object).where(X[c].notna(), "UNK").astype(str).values

        origin = cat("ORIGIN")
        dow_f = d.dt.dayofweek.to_numpy(dtype=float, na_value=np.nan)
        dep_hour = _hour(X["CRS_DEP_TIME"])

        return pd.DataFrame(
            {
                "carrier": cat("OP_UNIQUE_CARRIER"),
                "origin": origin,
                "dest": cat("DEST"),
                "month": d.dt.month.values,
                "dow": d.dt.dayofweek.values,
                "dep_hour": dep_hour,
                "arr_hour": _hour(X["CRS_ARR_TIME"]),
                "distance": pd.to_numeric(X["DISTANCE"], errors="coerce").values,
                "is_weekend": np.where(np.isnan(dow_f), np.nan, (dow_f >= 5).astype(float)),
                "holiday_dist": _holiday_dist(d),
                "occupancy": self._occupancy(origin, dow_f, dep_hour),
            }
        )[FEATURES]
