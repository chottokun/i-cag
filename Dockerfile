FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN useradd -m -u 10001 appuser

COPY pyproject.toml README.md config.example.yaml ./
COPY src ./src

RUN pip install --no-cache-dir . && \
    mkdir -p /data /snapshots && \
    chown -R appuser:appuser /app /data /snapshots

USER appuser

ENV CAG_DATA_DIR=/data \
    CAG_SNAPSHOT_DIR=/snapshots \
    CAG_HOST=0.0.0.0 \
    CAG_PORT=8090

EXPOSE 8090

CMD ["cag-gateway"]
