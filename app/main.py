import logging
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import Counter as PromCounter
from prometheus_client import Gauge
from prometheus_fastapi_instrumentator import Instrumentator

from app.columns import CLASSES
from app.config import git_sha, labels_dir, predictions_dir
from app.prediction_log import SANDBOX, LabelLog, PredictionLog
from app.predictor import load_predictor
from app.schemas import ClassifyRequest, ClassifyResponse, LabelsRequest

logger = logging.getLogger("flight_api")

# Exposed as predictions_total{class="..."}: one increment per flight classified in live
# traffic (sandbox requests and smoke tests are not counted).
PREDICTIONS = PromCounter("predictions", "Flights classified, by predicted class", ["class"])
for _cls in CLASSES:
    PREDICTIONS.labels(**{"class": _cls})  # series exist (at 0) before the first request

# POST /labels: deliveries by mode and status, and the macro-F1 of the last labelled request
# (a quick live signal; the daily src.monitoring.evaluate gives the per-airline/airport view).
LABELS_RECEIVED = PromCounter(
    "labels_received", "Label deliveries from the leaderboard", ["mode", "status"]
)
LABELS_MACRO_F1 = Gauge("labels_batch_macro_f1", "Macro-F1 of the last labelled request", ["mode"])
LABELS_LAST = Gauge(
    "labels_last_received_timestamp_seconds", "Time of the last labels received", ["mode"]
)

# Requests with this header (deploy smoke test, scripts/check_endpoint.py) are answered
# normally but not logged nor counted, so they never reach the monitoring.
SMOKE_HEADER = "x-smoke-test"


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
    app.state.label_log = LabelLog(labels_dir(), app.state.prediction_log)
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
    if request.headers.get(SMOKE_HEADER):
        return {"classifications": predictions}
    if body.mode != SANDBOX:
        for cls, n in Counter(predictions).items():
            PREDICTIONS.labels(**{"class": cls}).inc(n)
    request.app.state.prediction_log.write(
        body.instances, predictions, predictor.version, body.request_id, body.mode
    )
    return {"classifications": predictions}


@app.post("/labels")
def labels(body: LabelsRequest, request: Request):
    """True labels of an earlier /classify request, sent by the leaderboard.

    Answers 200 whenever the delivery was handled (an unknown request_id included: a retry
    would not help). Answers 503 if the labels could not be stored, so the leaderboard
    retries the delivery later.
    """
    try:
        result = request.app.state.label_log.receive(
            body.request_id, body.mode, body.labels, body.outcomes, CLASSES
        )
    except OSError:
        logger.exception("Could not store the labels of request %s", body.request_id)
        raise HTTPException(
            status_code=503, detail="Labels could not be stored; retry later"
        ) from None
    mode = body.mode or "unknown"
    LABELS_RECEIVED.labels(mode=mode, status=result["status"]).inc()
    if result["n"]:
        LABELS_LAST.labels(mode=mode).set_to_current_time()
    if result["macro_f1"] is not None:
        LABELS_MACRO_F1.labels(mode=mode).set(result["macro_f1"])
    if result["status"] != "stored":
        logger.warning("Labels of request %s: %s", body.request_id, result["status"])
    return {"status": "received", "detail": result["status"], "n": result["n"]}
