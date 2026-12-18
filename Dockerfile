# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/src

WORKDIR /app

# Install pinned Python dependencies first for better layer caching.
# CPU-only PyTorch is installed from the official PyTorch CPU wheel index.
COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.txt

# Copy required application/runtime files (no local model caches/chroma store).
COPY app ./app
COPY src ./src
COPY guardrails ./guardrails
COPY mlops ./mlops
COPY prompts ./prompts
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/help_center.json ./data/help_center.json
COPY models ./models

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
