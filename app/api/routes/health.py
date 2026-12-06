"""
Health check endpoints.

Provides system health, model status, and GPU diagnostics.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.dependencies import get_metadata_store, get_ollama_client, get_vector_store

router = APIRouter()


@router.get("/health")
async def health_check() -> dict:
    """Basic health check."""
    return {"status": "healthy", "service": "mnemos"}


@router.get("/health/detailed")
async def detailed_health() -> dict:
    """Detailed health check with system info."""
    settings = get_settings()

    # GPU info
    gpu_info = settings.get_gpu_info()

    # Storage stats
    try:
        vector_stats = get_vector_store().get_stats()
    except Exception:
        vector_stats = {"error": "Vector store unavailable"}

    try:
        metadata_store = get_metadata_store()
        videos = metadata_store.list_videos()
        db_stats = {"total_videos": len(videos)}
    except Exception:
        db_stats = {"error": "Metadata store unavailable"}

    # Ollama status
    try:
        ollama = get_ollama_client()
        ollama_health = await ollama.health_check()
    except Exception:
        ollama_health = {"error": "Ollama unavailable"}

    return {
        "status": "healthy",
        "version": settings.app.version,
        "device": gpu_info,
        "vector_store": vector_stats,
        "metadata_store": db_stats,
        "ollama": ollama_health,
    }
