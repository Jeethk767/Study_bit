FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY alembic.ini .
COPY alembic ./alembic
COPY app ./app

# Run as an unprivileged user; uploads live on a mounted volume.
RUN useradd --create-home --uid 10001 studypal \
    && mkdir -p /data/uploads \
    && chown -R studypal:studypal /data
USER studypal

ENV STORAGE_DIR=/data/uploads
EXPOSE 8000

# The same image runs the API (default), the worker (python -m app.worker)
# and migrations (alembic upgrade head); docker-compose.yml picks the command.
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
