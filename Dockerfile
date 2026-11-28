FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
RUN useradd --create-home --uid 10001 appuser

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

COPY data ./data
COPY artifacts ./artifacts
RUN chown -R appuser:appuser /app
USER appuser

ENV SCOPILOT_DATA_DIR=/app/data \
    SCOPILOT_ARTIFACTS_DIR=/app/artifacts

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "scopilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
