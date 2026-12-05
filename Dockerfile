FROM python:3.14.5-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    UV_PYTHON=/usr/local/bin/python \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY .python-version pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev --no-editable

COPY data ./data

RUN useradd --create-home --shell /bin/sh appuser
USER appuser

CMD ["python", "-m", "bondforge.api.main", "--input", "data/sample_bonds.json"]
