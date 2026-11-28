FROM python:3.11-slim
WORKDIR /app
# A imagem não tem git: o commit chega pela variável GIT_SHA (tag git_sha), por isso
# cala-se o aviso do GitPython que o MLflow usa para o detetar sozinho.
ENV GIT_PYTHON_REFRESH=quiet
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY configs/ configs/
ENTRYPOINT ["python", "-m", "src.train.train"]
CMD ["--config", "configs/train.yaml"]
