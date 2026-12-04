FROM python:3.14.5-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src

RUN python -m pip install --no-cache-dir .

COPY data ./data

RUN useradd --create-home --shell /bin/sh appuser
USER appuser

CMD ["python", "-m", "bondforge.api.main", "--input", "data/sample_bonds.json"]
