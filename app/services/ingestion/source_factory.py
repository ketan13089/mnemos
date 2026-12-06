"""
Video source factory providing unified access to different video inputs.

Supports: local video files, YouTube URLs (via yt-dlp), webcam, and RTSP streams.
All sources produce a common interface for frame extraction.
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Metadata extracted from a video source."""
    filepath: str
    source_type: str  # file, youtube, webcam, rtsp
    source_uri: str
    fps: float = 0.0
    width: int = 0
    height: int = 0
    duration_seconds: float = 0.0
    total_frames: int = 0
    filename: str = ""


@dataclass
class ExtractedFrame:
    """A single extracted video frame with metadata."""
    frame: np.ndarray
    timestamp: float  # seconds from video start
    frame_index: int
    is_keyframe: bool = False


class VideoSource(ABC):
    """Abstract base class for video sources."""

    @abstractmethod
    def prepare(self) -> VideoMetadata:
        """Prepare the source and return metadata."""
        ...

    @abstractmethod
    def get_capture(self) -> cv2.VideoCapture:
        """Get an OpenCV VideoCapture object."""
        ...

    @abstractmethod
    def cleanup(self) -> None:
        """Clean up temporary resources."""
        ...


class FileSource(VideoSource):
    """Local video file source."""

    def __init__(self, filepath: str | Path) -> None:
        self._filepath = Path(filepath)
        if not self._filepath.exists():
            raise FileNotFoundError(f"Video file not found: {self._filepath}")

    def prepare(self) -> VideoMetadata:
        cap = cv2.VideoCapture(str(self._filepath))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {self._filepath}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0
        cap.release()

        return VideoMetadata(
            filepath=str(self._filepath),
            source_type="file",
            source_uri=str(self._filepath),
            fps=fps,
            width=width,
            height=height,
            duration_seconds=duration,
            total_frames=total_frames,
            filename=self._filepath.name,
        )

    def get_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(self._filepath))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self._filepath}")
        return cap

    def cleanup(self) -> None:
        pass  # Nothing to clean up for local files


class YouTubeSource(VideoSource):
    """YouTube video source using yt-dlp for downloading."""

    YOUTUBE_PATTERN = re.compile(
        r"(https?://)?(www\.)?(youtube\.com/watch\?v=|youtu\.be/|youtube\.com/shorts/)[\w-]+"
    )

    def __init__(self, url: str, settings: Settings) -> None:
        if not self.YOUTUBE_PATTERN.match(url):
            raise ValueError(f"Invalid YouTube URL: {url}")
        self._url = url
        self._settings = settings
        self._download_path: Path | None = None
        self._temp_dir: tempfile.TemporaryDirectory | None = None

    def prepare(self) -> VideoMetadata:
        """Download video using yt-dlp and extract metadata."""
        self._temp_dir = tempfile.TemporaryDirectory(prefix="mnemos_yt_")
        output_template = str(Path(self._temp_dir.name) / "%(title)s.%(ext)s")

        cmd = [
            "yt-dlp",
            "-f", self._settings.video.youtube_format,
            "--merge-output-format", "mp4",
            "-o", output_template,
            "--no-playlist",
            "--js-runtimes", "node",  # YouTube needs a JS runtime; yt-dlp only enables deno by default
            "--quiet",
            self._url,
        ]

        logger.info("Downloading YouTube video", extra={"url": self._url})
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
        except FileNotFoundError:
            raise RuntimeError(
                "yt-dlp not found. Install it with: pip install yt-dlp"
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"yt-dlp download failed: {e.stderr}")

        # Find the downloaded file
        downloaded_files = list(Path(self._temp_dir.name).glob("*.mp4"))
        if not downloaded_files:
            downloaded_files = list(Path(self._temp_dir.name).glob("*.*"))
        if not downloaded_files:
            raise RuntimeError("yt-dlp produced no output files")

        self._download_path = downloaded_files[0]
        logger.info("YouTube download complete", extra={"path": str(self._download_path)})

        # Extract metadata
        file_source = FileSource(self._download_path)
        metadata = file_source.prepare()
        metadata.source_type = "youtube"
        metadata.source_uri = self._url
        return metadata

    def get_capture(self) -> cv2.VideoCapture:
        if self._download_path is None:
            raise RuntimeError("Call prepare() before get_capture()")
        cap = cv2.VideoCapture(str(self._download_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open downloaded video: {self._download_path}")
        return cap

    def cleanup(self) -> None:
        if self._temp_dir:
            self._temp_dir.cleanup()
            self._temp_dir = None
            logger.debug("YouTube temp files cleaned up")


class WebcamSource(VideoSource):
    """Webcam video source."""

    def __init__(self, device_index: int = 0) -> None:
        self._device_index = device_index

    def prepare(self) -> VideoMetadata:
        cap = cv2.VideoCapture(self._device_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open webcam device {self._device_index}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        return VideoMetadata(
            filepath=f"webcam:{self._device_index}",
            source_type="webcam",
            source_uri=f"webcam:{self._device_index}",
            fps=fps,
            width=width,
            height=height,
            duration_seconds=0.0,  # Live stream, unknown duration
            total_frames=0,
            filename=f"webcam_{self._device_index}",
        )

    def get_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self._device_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open webcam device {self._device_index}")
        return cap

    def cleanup(self) -> None:
        pass


class RTSPSource(VideoSource):
    """RTSP stream source."""

    def __init__(self, url: str) -> None:
        self._url = url

    def prepare(self) -> VideoMetadata:
        cap = cv2.VideoCapture(self._url)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open RTSP stream: {self._url}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        return VideoMetadata(
            filepath=self._url,
            source_type="rtsp",
            source_uri=self._url,
            fps=fps,
            width=width,
            height=height,
            duration_seconds=0.0,
            total_frames=0,
            filename="rtsp_stream",
        )

    def get_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self._url)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open RTSP stream: {self._url}")
        return cap

    def cleanup(self) -> None:
        pass


def create_video_source(source_uri: str, settings: Settings) -> VideoSource:
    """
    Factory function to create the appropriate VideoSource.

    Args:
        source_uri: Path to video file, YouTube URL, webcam device, or RTSP URL.
        settings: Application settings.

    Returns:
        Appropriate VideoSource implementation.
    """
    source_uri = source_uri.strip()

    # YouTube URL
    if YouTubeSource.YOUTUBE_PATTERN.match(source_uri):
        return YouTubeSource(source_uri, settings)

    # RTSP stream
    if source_uri.lower().startswith("rtsp://"):
        return RTSPSource(source_uri)

    # Webcam (e.g., "webcam:0" or just "0")
    if source_uri.startswith("webcam:") or (source_uri.isdigit() and len(source_uri) <= 2):
        device = int(source_uri.replace("webcam:", ""))
        return WebcamSource(device)

    # File path (default)
    return FileSource(source_uri)
