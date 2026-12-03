FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
# The model is baked into the image (D4): scripts/fetch_model.py in the deploy,
# scripts/make_dummy_model.py in CI. Without it the API starts but /health answers 503.
COPY model/ /app/model/

# UID 10001: the prediction-log folder on VM2 belongs to this user.
RUN useradd --uid 10001 --no-create-home api
USER 10001

# Shown in /health so we can tell which commit is running (deploy.yml passes it).
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA} \
    MODEL_PATH=/app/model \
    MAX_BATCH_SIZE=10000

EXPOSE 8000

# One worker: the container has 768 MB (docs/contracts.md, section 3).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
