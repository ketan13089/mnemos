"""
Video ingestor for frame extraction with configurable FPS sampling.

Handles frame extraction, downscaling, deduplication, and scene-change detection.
Designed for memory-efficient processing of long videos.
"""

from __future__ import annotations

import logging
from collections.abc import Generator

import cv2
import numpy as np

from app.config import Settings
from app.services.ingestion.scene_detector import SceneDetector
from app.services.ingestion.source_factory import (
    ExtractedFrame,
    VideoMetadata,
    VideoSource,
)
from app.services.vision.frame_deduplicator import FrameDeduplicator

logger = logging.getLogger(__name__)


class VideoIngestor:
    """
    Extracts frames from a video source at a configurable sample rate.

    Features:
      - Configurable FPS sampling (default 1 FPS)
      - Resolution downscaling for memory efficiency
      - Frame deduplication (skip near-identical frames)
      - Scene-change detection for keyframe marking
      - Generator-based to avoid loading all frames into memory
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._fps_sample_rate = settings.video.fps_sample_rate
        self._max_width = settings.video.max_resolution[0]
        self._max_height = settings.video.max_resolution[1]
        self._scene_detector = SceneDetector(settings)
        self._deduplicator = FrameDeduplicator(settings)

    def extract_frames(
        self,
        source: VideoSource,
        metadata: VideoMetadata,
    ) -> Generator[ExtractedFrame, None, None]:
        """
        Extract frames from a video source at the configured sample rate.

        Yields ExtractedFrame objects with timestamps and keyframe flags.
        Automatically skips near-duplicate frames and detects scene changes.

        Args:
            source: Prepared VideoSource instance.
            metadata: Video metadata from source.prepare().

        Yields:
            ExtractedFrame objects.
        """
        cap = source.get_capture()
        source_fps = metadata.fps or 30.0

        # Calculate frame interval for desired sample rate
        frame_interval = max(1, int(source_fps / self._fps_sample_rate))

        frame_count = 0
        extracted_count = 0
        skipped_dedup = 0

        logger.info(
            "Starting frame extraction",
            extra={
                "source": metadata.source_uri,
                "source_fps": source_fps,
                "sample_rate": self._fps_sample_rate,
                "frame_interval": frame_interval,
            },
        )

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Sample frames at desired rate
                if (frame_count - 1) % frame_interval != 0:
                    continue

                # Calculate timestamp
                timestamp = (frame_count - 1) / source_fps

                # Downscale if needed
                frame = self._maybe_downscale(frame)

                # Check for deduplication
                if self._settings.frame.dedup_enabled and self._deduplicator.is_duplicate(frame):
                    skipped_dedup += 1
                    continue

                # Detect scene change
                is_scene_change = self._scene_detector.is_scene_change(frame)

                # Force keyframe at regular intervals
                force_keyframe = (
                    extracted_count == 0
                    or (timestamp % self._settings.frame.keyframe_interval) < (1.0 / self._fps_sample_rate)
                )

                extracted_count += 1

                yield ExtractedFrame(
                    frame=frame,
                    timestamp=timestamp,
                    frame_index=extracted_count - 1,
                    is_keyframe=is_scene_change or force_keyframe,
                )

                # Log progress periodically
                if extracted_count % 100 == 0:
                    logger.info(
                        "Frame extraction progress",
                        extra={
                            "extracted": extracted_count,
                            "total_read": frame_count,
                            "skipped_dedup": skipped_dedup,
                            "timestamp": f"{timestamp:.1f}s",
                        },
                    )

        finally:
            cap.release()

        logger.info(
            "Frame extraction complete",
            extra={
                "total_read": frame_count,
                "extracted": extracted_count,
                "skipped_dedup": skipped_dedup,
            },
        )

    def _maybe_downscale(self, frame: np.ndarray) -> np.ndarray:
        """Downscale frame if it exceeds max resolution."""
        h, w = frame.shape[:2]
        if w <= self._max_width and h <= self._max_height:
            return frame

        # Calculate scale factor preserving aspect ratio
        scale = min(self._max_width / w, self._max_height / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def get_frame_at_timestamp(
        self, source: VideoSource, timestamp: float
    ) -> np.ndarray | None:
        """Get a single frame at a specific timestamp."""
        cap = source.get_capture()
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ret, frame = cap.read()
            if ret:
                return self._maybe_downscale(frame)
            return None
        finally:
            cap.release()
