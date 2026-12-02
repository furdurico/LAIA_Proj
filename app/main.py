import logging
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import Counter as PromCounter
from prometheus_fastapi_instrumentator import Instrumentator

from app.columns import CLASSES
from app.config import git_sha, predictions_dir
from app.prediction_log import PredictionLog
from app.predictor import load_predictor
from app.schemas import ClassifyRequest, ClassifyResponse

logger = logging.getLogger("flight_api")

# Exposed as predictions_total{class="..."}: one increment per flight classified.
PREDICTIONS = PromCounter("predictions", "Flights classified, by predicted class", ["class"])
for _cls in CLASSES:
    PREDICTIONS.labels(**{"class": _cls})  # series exist (at 0) before the first request


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = None
    try:
        app.state.predictor = load_predictor()  # once at startup, not per request
    except Exception:
        # Keep the process up so /health can answer 503 (the deploy's smoke test and
        # healthcheck then fail visibly) instead of a silent crash loop.
        logger.exception("Model could not be loaded; /health and /classify will answer 503")
    app.state.prediction_log = PredictionLog(predictions_dir())
    yield


app = FastAPI(title="Flight delay severity API", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, include_in_schema=False)  # GET /metrics


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Default handler echoes the full input back (whole batch); keep only where + why.
    errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health(request: Request):
    predictor = request.app.state.predictor
    if predictor is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "model_loaded": False, "git_sha": git_sha()},
        )
    return {
        "status": "ok",
        "model_loaded": True,
        "model": predictor.name,
        "model_version": predictor.version,
        "git_sha": git_sha(),
    }


# Plain `def` (not async): predict() is CPU-bound/blocking, so FastAPI runs it
# in a threadpool instead of blocking the event loop.
@app.post("/classify", response_model=ClassifyResponse)
def classify(body: ClassifyRequest, request: Request):
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    predictions = predictor.predict(body.to_dataframe())
    if len(predictions) != len(body.instances) or any(p not in CLASSES for p in predictions):
        logger.error("Predictor returned an invalid output")
        raise HTTPException(status_code=500, detail="Model returned an invalid prediction")
    for cls, n in Counter(predictions).items():
        PREDICTIONS.labels(**{"class": cls}).inc(n)
    request.app.state.prediction_log.write(body.instances, predictions, predictor.version)
    return {"classifications": predictions}
