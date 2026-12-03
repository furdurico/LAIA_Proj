from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from app.columns import CLASSES
from app.config import allow_fake_model, model_path, model_uri


class Predictor(ABC):
    """What the API needs from a model; the API knows nothing else about it."""

    name: str = "predictor"
    version: str | None = None

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> list[str]:
        """One class label (see CLASSES) per row of df, same order."""


class FakePredictor(Predictor):
    """Always 'on_time'. Tests only: enabled with ALLOW_FAKE_MODEL=1."""

    name = "fake"

    def predict(self, df: pd.DataFrame) -> list[str]:
        return [CLASSES[0]] * len(df)


class MlflowPredictor(Predictor):
    """Wraps an MLflow pyfunc model (a local folder or any MLflow model URI)."""

    name = "mlflow"

    def __init__(self, source: str):
        import mlflow.pyfunc  # imported here: not needed when serving the fake model

        self._model = mlflow.pyfunc.load_model(source)
        # scripts/fetch_model.py writes the registry version next to the model.
        version_file = Path(source) / "VERSION"
        if version_file.is_file():
            self.version = version_file.read_text().strip()

    def predict(self, df: pd.DataFrame) -> list[str]:
        return [str(v) for v in self._model.predict(df)]


def load_predictor() -> Predictor:
    """MODEL_URI (dev) > MODEL_PATH (the model baked into the image) > fake (tests only).

    Raises if no real model can be loaded; the API then answers 503 instead of
    silently serving a fake model.
    """
    uri = model_uri()
    if uri:
        return MlflowPredictor(uri)
    path = model_path()
    if (path / "MLmodel").is_file():
        return MlflowPredictor(str(path))
    if allow_fake_model():
        return FakePredictor()
    raise FileNotFoundError(
        f"No model found: MODEL_URI is unset and {path / 'MLmodel'} does not exist"
    )
