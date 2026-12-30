# The agent + API (FastAPI on port 8000). Build and run with `make docker-api`.
# Needs the warehouse from `make dbt` (mounted read-only at /data) and Postgres with the vector
# index; the embedding and reranker models (~1.2 GB) download into a volume on first start.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    DATA_DIR=/data
WORKDIR /app

# CPU-only PyTorch: the default wheel bundles ~3 GB of CUDA libraries this image never uses.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install torch --index-url "${TORCH_INDEX_URL}"

# Dependencies in their own layer, so code changes don't reinstall them.
COPY pyproject.toml ./
RUN python -c "import tomllib; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(deps['dependencies'] + deps['optional-dependencies']['serving']))" \
    > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

COPY README.md ./
COPY ingestion ingestion
COPY rag rag
COPY agent agent
COPY api api
RUN pip install --no-deps . \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /models /data \
    && chown app /models

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
