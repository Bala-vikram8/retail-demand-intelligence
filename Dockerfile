# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    PYSPARK_PYTHON=python3 \
    PYSPARK_DRIVER_PYTHON=python3 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    libpq-dev \
    libgomp1 \
    openjdk-17-jre-headless \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Dynamically link JAVA_HOME across amd64 / arm64 architectures
RUN ln -sf "$(dirname "$(dirname "$(readlink -f "$(which java)")")")" /usr/lib/jvm/default-java
ENV JAVA_HOME=/usr/lib/jvm/default-java

COPY pyproject.toml requirements.lock* ./
RUN pip install --upgrade pip && \
    if [ -s requirements.lock ]; then \
        pip install --no-cache-dir -r requirements.lock; \
    else \
        pip install --no-cache-dir ".[dev]"; \
    fi

# Pre-bundle Delta Lake 3.2.1 JARs directly into PySpark jars/ for deterministic zero-network ACID execution
RUN SPARK_JARS_DIR="$(python -c 'import os, pyspark; print(os.path.join(os.path.dirname(pyspark.__file__), "jars"))')" && \
    curl -fsSL "https://repo1.maven.org/maven2/io/delta/delta-spark_2.12/3.2.1/delta-spark_2.12-3.2.1.jar" -o "${SPARK_JARS_DIR}/delta-spark_2.12-3.2.1.jar" && \
    curl -fsSL "https://repo1.maven.org/maven2/io/delta/delta-storage/3.2.1/delta-storage-3.2.1.jar" -o "${SPARK_JARS_DIR}/delta-storage-3.2.1.jar" && \
    curl -fsSL "https://repo1.maven.org/maven2/org/antlr/antlr4-runtime/4.9.3/antlr4-runtime-4.9.3.jar" -o "${SPARK_JARS_DIR}/antlr4-runtime-4.9.3.jar"

COPY backend ./backend
COPY pipelines ./pipelines
COPY features ./features
COPY forecasting ./forecasting
COPY models ./models
COPY workers ./workers
COPY inventory_simulation ./inventory_simulation
COPY evaluation ./evaluation
COPY scripts ./scripts
COPY tests ./tests
COPY data/manifest ./data/manifest
COPY data/fixtures ./data/fixtures

RUN mkdir -p /app/data/lakehouse /app/artifacts /app/results /mlflow/artifacts && \
    addgroup --system appgroup && adduser --system --ingroup appgroup --home /home/appuser appuser && \
    chown -R appuser:appgroup /app /mlflow /home/appuser

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health/live || exit 1

CMD ["sh", "-c", "alembic -c /app/backend/alembic.ini upgrade head && uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"]
