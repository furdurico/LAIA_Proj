from abc import ABC, abstractmethod

import pandas as pd

from app.columns import CLASSES
from app.config import model_uri


class Predictor(ABC):
    """What the API needs from a model; the API knows nothing else about it."""

    name: str = "predictor"

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> list[str]:
        """One class label (see CLASSES) per row of df, same order."""


class FakePredictor(Predictor):
    """Placeholder until the real model exists: always 'on_time'."""

    name = "fake"

    def predict(self, df: pd.DataFrame) -> list[str]:
        return [CLASSES[0]] * len(df)


def load_predictor() -> Predictor:
    uri = model_uri()
    if uri:
        # TODO: load the MLflow model from `uri` (mlflow.pyfunc.load_model) and
        # wrap it in a Predictor. Fail loudly instead of silently serving the
        # fake model when a real one was requested.
        raise NotImplementedError(f"MODEL_URI={uri!r} set but MLflow loading is not implemented yet")
    return FakePredictor()
