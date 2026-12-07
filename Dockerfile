# Python 3.13 matches CI. Default command: the FastAPI service.
# The Streamlit UI uses this same image with a different command (see docker-compose.yml).
# Nothing private is copied in: data/, exports/, eval outputs and .env are excluded by .dockerignore,
# and models and secrets are supplied at run time through environment variables.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

# libpq5 is the PostgreSQL client library the psycopg driver loads at run time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq5 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app

WORKDIR /app

# Runtime dependencies only (requirements-dev.txt is not copied).
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY src/ ./src/

# Writable locations for runtime output. Mount ./data and ./exports over these when running.
RUN mkdir -p /app/data /app/exports && chown -R app:app /app/data /app/exports

USER app

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
