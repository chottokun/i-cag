FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

RUN useradd -m -u 10001 appuser

# 1) Install locked dependencies only (cached layer)
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project

# 2) Install the project itself
COPY config.example.yaml ./
COPY src ./src
RUN uv sync --locked --no-dev && \
    mkdir -p /data /snapshots && \
    chown -R appuser:appuser /app /data /snapshots

USER appuser

ENV PATH="/opt/venv/bin:$PATH" \
    CAG_DATA_DIR=/data \
    CAG_SNAPSHOT_DIR=/snapshots \
    CAG_HOST=0.0.0.0 \
    CAG_PORT=8090

EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=3)"]

CMD ["cag-gateway"]
