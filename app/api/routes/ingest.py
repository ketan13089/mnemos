"""
Video ingestion API endpoints.

Supports file upload, YouTube URL, and processing status.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, UploadFile
from pydantic import BaseModel

from app.config import get_settings
from app.dependencies import get_metadata_store

router = APIRouter()
logger = logging.getLogger(__name__)


class IngestURLRequest(BaseModel):
    """Request body for URL-based ingestion."""
    url: str
    chunk_strategy: str = "time"
    fps_sample_rate: float | None = None


class IngestResponse(BaseModel):
    """Response for ingestion requests."""
    video_id: str
    status: str
    message: str


class VideoStatusResponse(BaseModel):
    """Response for video status queries."""
    video_id: str
    filename: str
    source_type: str
    status: str
    current_stage: str | None = None
    duration_seconds: float | None
    stats: dict[str, Any] = {}


@router.post("/file", response_model=IngestResponse)
async def ingest_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    chunk_strategy: str = Form("time"),
) -> IngestResponse:
    """
    Upload and process a video file.

    The file is saved to the upload directory and processing starts
    in the background. Use GET /status/{video_id} to check progress.
    """
    settings = get_settings()
    metadata_store = get_metadata_store()

    # Save uploaded file
    upload_dir = Path(settings.storage.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / (file.filename or "uploaded_video.mp4")

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    logger.info(f"File uploaded: {file_path}")

    # Create video record
    video = metadata_store.create_video(
        filename=file.filename or "uploaded_video.mp4",
        source_type="file",
        source_uri=str(file_path),
    )

    # Start processing in background
    background_tasks.add_task(_run_pipeline, video.id, str(file_path), chunk_strategy)

    return IngestResponse(
        video_id=video.id,
        status="processing",
        message=f"Video '{file.filename}' uploaded. Processing started.",
    )


@router.post("/url", response_model=IngestResponse)
async def ingest_url(
    background_tasks: BackgroundTasks,
    request: IngestURLRequest,
) -> IngestResponse:
    """
    Process a video from a URL (YouTube, direct link, etc).

    The video is downloaded and processing starts in the background.
    """
    metadata_store = get_metadata_store()

    # Create video record
    video = metadata_store.create_video(
        filename=request.url.split("/")[-1] or "url_video",
        source_type="youtube" if "youtube" in request.url or "youtu.be" in request.url else "url",
        source_uri=request.url,
    )

    # Start processing in background
    background_tasks.add_task(
        _run_pipeline, video.id, request.url, request.chunk_strategy
    )

    return IngestResponse(
        video_id=video.id,
        status="processing",
        message=f"Processing started for: {request.url}",
    )


@router.get("/status/{video_id}", response_model=VideoStatusResponse)
async def get_video_status(video_id: str) -> VideoStatusResponse:
    """Get the processing status and statistics for a video."""
    metadata_store = get_metadata_store()

    video = metadata_store.get_video(video_id)
    if not video:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"Video {video_id} not found")

    stats = metadata_store.get_video_stats(video_id)

    return VideoStatusResponse(
        video_id=video.id,
        filename=video.filename,
        source_type=video.source_type,
        status=video.status,
        current_stage=video.current_stage,
        duration_seconds=video.duration_seconds,
        stats=stats,
    )


@router.get("/videos")
async def list_videos() -> list[dict[str, Any]]:
    """List all processed videos."""
    metadata_store = get_metadata_store()
    videos = metadata_store.list_videos()
    return [
        {
            "id": v.id,
            "filename": v.filename,
            "source_type": v.source_type,
            "status": v.status,
            "duration_seconds": v.duration_seconds,
            "created_at": v.created_at.isoformat() if v.created_at else None,
        }
        for v in videos
    ]


async def _run_pipeline(video_id: str, source_uri: str, chunk_strategy: str) -> None:
    """Run the full processing pipeline in the background."""
    try:
        from app.services.pipeline import ProcessingPipeline
        pipeline = ProcessingPipeline()
        await pipeline.process_video(video_id, source_uri, chunk_strategy)
    except Exception as e:
        logger.error(f"Pipeline failed for video {video_id}: {e}", exc_info=True)
        metadata_store = get_metadata_store()
        metadata_store.update_video_status(video_id, "failed")
