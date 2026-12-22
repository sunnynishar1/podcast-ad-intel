# One image for both the API and the Celery worker: same code, different command.
FROM python:3.11-slim

WORKDIR /app

# Dependencies first, code second: Docker caches each step, so editing a .py
# file does not re-run the slow pip install (only a requirements change does).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./
COPY data/gold ./data/gold

# Embedding model cache inside a volume (see compose), so it downloads once.
ENV FASTEMBED_CACHE_PATH=/models \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    PYTHONUNBUFFERED=1

# Run as a normal user, not root: if the app is ever exploited, the attacker
# doesn't get root inside the container.
RUN useradd --create-home app && mkdir -p /models /app/outputs && chown -R app /models /app
USER app

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
