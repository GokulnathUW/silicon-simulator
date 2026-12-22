# FastAPI backend. Simulations run in this same process.
FROM python:3.15-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install dependencies before copying the application so this layer stays cached.
# Python 3.15 has no wheel for some packages, so the image needs a C compiler.
COPY pyproject.toml uv.lock ./
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && uv sync --frozen --no-dev

COPY config.py ./
COPY api ./api
COPY simulator ./simulator
COPY database ./database
COPY prompts ./prompts

RUN mkdir -p /app/data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PYTHONUNBUFFERED=1

EXPOSE 8080

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]