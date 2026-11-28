from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/parquet")
OUT.mkdir(parents=True, exist_ok=True)

COLS = [
    "FL_DATE",
    "OP_UNIQUE_CARRIER",
    "OP_CARRIER_FL_NUM",
    "ORIGIN",
    "DEST",
    "CRS_DEP_TIME",
    "CRS_ARR_TIME",
    "CRS_ELAPSED_TIME",
    "DISTANCE",
    "CANCELLED",
    "DIVERTED",
    "ARR_DELAY",
]


def convert(csv_path: Path) -> None:
    out = OUT / f"{csv_path.stem}.parquet"
    if out.exists():
        return
    df = pd.read_csv(csv_path, usecols=COLS)
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"], format="%m/%d/%Y %I:%M:%S %p").dt.strftime(
        "%Y-%m-%d"
    )
    df = df.astype(
        {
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
    )
    df.to_parquet(out, index=False, compression="zstd")
    print(f"{out.name}: {len(df):,} linhas")


if __name__ == "__main__":
    for f in sorted(RAW.glob("*.csv")):
        convert(f)
