# PRAXIS — Production Docker Image
# Multi-stage build for clinical decision support API

# ── Stage 1: Build ──────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy source code
COPY src/ src/
COPY pyproject.toml .

# Create non-root user
RUN useradd -m -u 1000 praxis
USER praxis

# Create data directories
RUN mkdir -p data/raw data/processed data/features checkpoints

# Environment variables
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

# Expose port
EXPOSE ${PORT}

# Run FastAPI with uvicorn
CMD ["python", "-m", "uvicorn", "praxis.serving.api:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
