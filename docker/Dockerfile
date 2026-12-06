# syntax=docker/dockerfile:1
# MNEMOS - Live Multimodal RAG for Video & Audio Streams

# ----- Stage 1: Base -----
FROM python:3.12-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ----- Stage 2: Dependencies -----
FROM base AS deps

COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# ----- Stage 3: Application -----
FROM deps AS app

COPY . .

# Create data directories
RUN mkdir -p data/chroma data/sqlite data/uploads data/models data/logs

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Run
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
