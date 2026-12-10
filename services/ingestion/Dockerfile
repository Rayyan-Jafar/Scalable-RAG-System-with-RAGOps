# syntax=docker/dockerfile:1.7
# Build context is the repository root (see docker-compose.yml) so the shared library can be copied in.
# One image, two roles: `ingestion-api` (default CMD) and `ingestion-worker` (command override).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
RUN useradd --create-home --uid 10001 app
# OpenCV (used by the OCR engine) needs these shared libraries even when headless.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Dependencies first: this layer is cached until requirements change.
COPY services/ingestion/requirements.txt /tmp/requirements.txt
COPY services/common /opt/ragcommon
RUN pip install -r /tmp/requirements.txt /opt/ragcommon

# Bake the tokenizer (chunk sizes are measured in the embedding model's own tokens) and the
# OCR models (3 of the 5 policy PDFs are scanned images) into the image.
ENV TOKENIZER_PATH=/opt/tokenizer/bge-small-en-v1.5.json \
    OCR_ENGINE=rapidocr \
    OCR_CACHE_DIR=/data/ocr-cache
COPY services/ingestion/warmup.py /tmp/warmup.py
RUN python /tmp/warmup.py \
 && mkdir -p /data/uploads /data/ocr-cache \
 && chown -R app:app /data/uploads /data/ocr-cache

COPY services/ingestion/app ./app
USER app
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2).status == 200 else 1)"

# One process per container: scale with replicas, not with in-process workers.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--timeout-graceful-shutdown", "20"]
