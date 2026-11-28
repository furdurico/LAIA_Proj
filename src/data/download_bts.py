"""Descarrega os meses do BTS (zips pré-gerados) e grava Parquet com o schema do to_parquet.py."""

import io
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

OUT = Path("data/parquet")
URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip"
)

RENAME = {
    "FlightDate": "FL_DATE",
    "Reporting_Airline": "OP_UNIQUE_CARRIER",
    "Flight_Number_Reporting_Airline": "OP_CARRIER_FL_NUM",
    "Origin": "ORIGIN",
    "Dest": "DEST",
    "CRSDepTime": "CRS_DEP_TIME",
    "CRSArrTime": "CRS_ARR_TIME",
    "CRSElapsedTime": "CRS_ELAPSED_TIME",
    "Distance": "DISTANCE",
    "Cancelled": "CANCELLED",
    "Diverted": "DIVERTED",
    "ArrDelay": "ARR_DELAY",
}
DTYPES = {
    "OP_UNIQUE_CARRIER": "string",
    "ORIGIN": "string",
    "DEST": "string",
    "OP_CARRIER_FL_NUM": "int32",
    "CRS_DEP_TIME": "int16",
    "CRS_ARR_TIME": "int16",
    "CRS_ELAPSED_TIME": "float32",
    "DISTANCE": "float32",
    "CANCELLED": "int8",
    "DIVERTED": "int8",
    "ARR_DELAY": "float32",
}


def ler_mes(ano, mes):
    url = URL.format(y=ano, m=mes)  # mês sem zero à esquerda
    for i in range(1, 5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r:
                dados = r.read()
            with zipfile.ZipFile(io.BytesIO(dados)) as z:
                nome = next(n for n in z.namelist() if n.lower().endswith(".csv"))
                with z.open(nome) as f:
                    return pd.read_csv(f, usecols=list(RENAME))
        except ValueError:
            raise  # colunas com outro nome: repetir não ajuda
        except Exception as e:
            print(f"  tentativa {i}/4 falhou: {e}")
            time.sleep(5 * i)
    raise SystemExit(f"Falhou o download de {ano}-{mes:02d}")


def converter(df, ano, mes):
    df = df.rename(columns=RENAME)
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"]).dt.strftime("%Y-%m-%d")
    datas = sorted(df["FL_DATE"].str[:7].unique())
    assert datas == [f"{ano}-{mes:02d}"], f"{ano}-{mes:02d}: contém datas de {datas}"
    return df.astype(DTYPES)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    existentes = sorted(OUT.glob("*.parquet"))
    # mesma ordem de colunas dos ficheiros que já tens
    ordem = pq.read_schema(existentes[0]).names if existentes else None
    for ano in (2022, 2023):
        for mes in range(1, 13):
            out = OUT / f"{ano}_{mes:02d}.parquet"
            if out.exists():
                continue
            print(f"{ano}-{mes:02d} ...", flush=True)
            df = converter(ler_mes(ano, mes), ano, mes)
            if ordem:
                df = df[ordem]
            df.to_parquet(out, index=False, compression="zstd")
            print(f"  {out.name}: {len(df):,} linhas")
