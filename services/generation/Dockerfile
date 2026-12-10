# syntax=docker/dockerfile:1.7
# Build context is the repository root (see docker-compose.yml) so the shared library can be copied in.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
RUN useradd --create-home --uid 10001 app

# Dependencies first: this layer is cached until requirements change.
COPY services/generation/requirements.txt /tmp/requirements.txt
COPY services/common /opt/ragcommon
RUN pip install -r /tmp/requirements.txt /opt/ragcommon

COPY services/generation/app ./app
USER app
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2).status == 200 else 1)"

# One process per container: scale with replicas, not with in-process workers.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--timeout-graceful-shutdown", "20"]
