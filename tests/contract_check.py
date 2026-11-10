import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")
m = mlflow.pyfunc.load_model("models:/flight-delay-classifier@staging")
s = pd.DataFrame([{
    "FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "ZZ", "OP_CARRIER_FL_NUM": 123,
    "ORIGIN": "XXX", "DEST": "JFK", "CRS_DEP_TIME": 1430, "CRS_ARR_TIME": 1800,
    "CRS_ELAPSED_TIME": 150.0, "DISTANCE": 900.0}])
print(m.predict(s))
