"""
FastAPI application entry point for MNEMOS.

Mounts API routes, WebSocket handlers, and Gradio frontend.
Uses lifespan events for startup/shutdown resource management.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Set up structured logging with structlog."""
    settings = get_settings()

    # Ensure log directory exists
    log_path = Path(settings.logging.file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer() if settings.logging.format.value == "console"
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(settings.logging.level)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure stdlib logging
    logging.basicConfig(
        level=getattr(logging, settings.logging.level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(settings.logging.file, encoding="utf-8"),
        ],
    )

    # Quiet noisy libraries
    for lib in ["ultralytics", "faster_whisper", "chromadb", "httpx", "httpcore"]:
        logging.getLogger(lib).setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup and shutdown hooks."""
    settings = get_settings()
    configure_logging()

    logger.info(
        "MNEMOS starting up",
        extra={
            "version": settings.app.version,
            "device": settings.device.resolved_device,
            "gpu_info": settings.get_gpu_info(),
        },
    )

    # Ensure data directories exist
    settings.ensure_directories()

    # Pre-initialize stores (lightweight, no model loading)
    from app.dependencies import get_metadata_store, get_vector_store
    get_metadata_store()
    get_vector_store()

    logger.info("MNEMOS startup complete")
    yield

    # Shutdown
    logger.info("MNEMOS shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app.name,
        version=settings.app.version,
        description="Live Multimodal RAG for Video & Audio Streams",
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount API routes
    from app.api.routes import health, ingest, query, stream
    app.include_router(health.router, prefix="/api", tags=["Health"])
    app.include_router(ingest.router, prefix="/api/ingest", tags=["Ingestion"])
    app.include_router(query.router, prefix="/api", tags=["Query"])
    app.include_router(stream.router, prefix="/api", tags=["Stream"])

    # Mount Gradio frontend
    try:
        from app.frontend.dashboard import create_dashboard
        gradio_app = create_dashboard()
        app = gr_mount(app, gradio_app, path="/dashboard")
    except ImportError:
        logger.warning("Gradio not available, frontend disabled")

    # Static files for uploads
    upload_dir = Path(settings.storage.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/uploads", StaticFiles(directory=str(upload_dir)), name="uploads")

    return app


def gr_mount(fastapi_app: FastAPI, gradio_app: object, path: str) -> FastAPI:
    """Mount Gradio app onto FastAPI. Handles import gracefully."""
    try:
        import gradio as gr
        fastapi_app = gr.mount_gradio_app(fastapi_app, gradio_app, path=path)
    except Exception as e:
        logger.warning(f"Failed to mount Gradio: {e}")
    return fastapi_app


# Create the app instance
app = create_app()


def run() -> None:
    """Run the application using uvicorn."""
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=settings.app.debug,
        workers=settings.app.workers,
    )


if __name__ == "__main__":
    run()
