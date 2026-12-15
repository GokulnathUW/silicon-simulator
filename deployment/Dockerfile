# FastAPI backend. Simulations run in this same process.
FROM python:3.15-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install dependencies before copying the application so this layer stays cached.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY config.py ./
COPY api ./api
COPY simulator ./simulator
COPY database ./database
COPY prompts ./prompts

RUN mkdir -p /app/data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
