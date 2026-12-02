# TalentForge: one container serves the API and the built UI on port 8000.
#   docker build -t talentforge .
#   docker run --env-file .env -p 8000:8000 talentforge      -> http://localhost:8000

# ---- 1. build the React UI ----
FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. the Python app ----
FROM python:3.12-slim AS app
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    FASTEMBED_CACHE_PATH=/app/.fastembed \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# dependencies first (cached unless pyproject or the lock file change)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ src/
COPY migrations/ migrations/
COPY alembic.ini ./
COPY data/synthetic/specs.json data/synthetic/specs.json
RUN uv sync --frozen --no-dev

# download the embedding model at build time, so the first request is not slow
RUN python -c "from talentforge.indexing.embeddings import get_embeddings; get_embeddings().embed_query('warm up')"

COPY --from=ui /ui/dist frontend/dist

RUN useradd --create-home --uid 10001 talentforge \
    && mkdir -p data/outbox data/eval \
    && chown -R talentforge:talentforge /app
USER talentforge

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health', timeout=4)"

# apply any new migrations, then serve (PORT is set by hosts such as Render)
CMD ["sh", "-c", "alembic upgrade head && uvicorn talentforge.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
