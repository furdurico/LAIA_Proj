import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.columns import CLASSES
from app.predictor import load_predictor
from app.schemas import ClassifyRequest, ClassifyResponse

logger = logging.getLogger("flight_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = load_predictor()  # once at startup, not per request
    yield


app = FastAPI(title="Flight delay severity API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Default handler echoes the full input back (whole batch); keep only where + why.
    errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health")
def health(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        return JSONResponse(status_code=503, content={"status": "unavailable", "model_loaded": False})
    return {"status": "ok", "model_loaded": True, "model": predictor.name}


# Plain `def` (not async): predict() is CPU-bound/blocking, so FastAPI runs it
# in a threadpool instead of blocking the event loop.
@app.post("/classify", response_model=ClassifyResponse)
def classify(body: ClassifyRequest, request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    predictions = predictor.predict(body.to_dataframe())
    if len(predictions) != len(body.instances) or any(p not in CLASSES for p in predictions):
        logger.error("Predictor returned an invalid output")
        raise HTTPException(status_code=500, detail="Model returned an invalid prediction")
    return {"classifications": predictions}
