FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY configs/ configs/
ENTRYPOINT ["python", "-m", "src.train.train"]
CMD ["--config", "configs/train.yaml"]
