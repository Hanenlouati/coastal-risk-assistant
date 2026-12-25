# API image: FastAPI + the agent + the local embedder. No secrets inside; keys come from the environment.
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE=/opt/models \
    LOG_DIR=/app/logs

WORKDIR /app

# 1) dependencies only (cached layer; runtime deps, no dev/experiment groups)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project

# 2) the embedding model, baked in so the container starts without downloading
COPY src/coastal/__init__.py src/coastal/embeddings.py src/coastal/
RUN python -c "from coastal.embeddings import embed; print(embed(['warm-up'], kind='query').shape)" \
    && chmod -R a+rX /opt/models

# 3) code and the data the API reads (chunks for keyword search, vectors for indexing, flood table)
COPY src ./src
COPY data/processed/chunks.json data/processed/papers_chunks.json \
     data/processed/embeddings_bge_small.npy data/processed/papers_embeddings_bge_small.npy ./data/processed/
COPY data/public ./data/public
COPY models ./models

RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown -R app /app/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/readyz', timeout=4)"
CMD ["uvicorn", "coastal.api:app", "--host", "0.0.0.0", "--port", "8000"]
