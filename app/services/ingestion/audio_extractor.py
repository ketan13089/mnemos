"""
Audio extraction from video files using FFmpeg subprocess.

Extracts audio to WAV format for consumption by faster-whisper.
Supports both full extraction and chunked extraction for streaming.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

from app.config import Settings

logger = logging.getLogger(__name__)


class AudioExtractor:
    """
    Extracts audio tracks from video files using FFmpeg.

    Produces mono WAV files at 16kHz sample rate (optimal for Whisper).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._sample_rate = settings.audio.sample_rate
        self._channels = settings.audio.channels
        self._chunk_duration = settings.audio.chunk_duration_seconds

    def extract_full_audio(self, video_path: str, output_path: str | None = None) -> str:
        """
        Extract the complete audio track from a video file.

        Args:
            video_path: Path to the video file.
            output_path: Optional output WAV path. Auto-generated if None.

        Returns:
            Path to the extracted WAV file.
        """
        if output_path is None:
            output_path = str(
                Path(video_path).with_suffix(".wav")
            )

        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vn",  # No video
            "-acodec", "pcm_s16le",  # 16-bit PCM
            "-ar", str(self._sample_rate),  # Sample rate
            "-ac", str(self._channels),  # Mono
            "-y",  # Overwrite
            output_path,
        ]

        logger.info(
            "Extracting audio",
            extra={"video": video_path, "output": output_path},
        )

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg audio extraction failed: {result.stderr[:500]}")
        except FileNotFoundError:
            raise RuntimeError(
                "FFmpeg not found. Install it from https://ffmpeg.org/download.html "
                "and ensure it's on your PATH."
            )

        logger.info("Audio extraction complete", extra={"output": output_path})
        return output_path

    def extract_audio_chunk(
        self,
        video_path: str,
        start_seconds: float,
        duration_seconds: float,
        output_dir: str | None = None,
    ) -> str:
        """
        Extract a specific time-range of audio from a video file.

        Args:
            video_path: Path to the video file.
            start_seconds: Start time in seconds.
            duration_seconds: Duration to extract in seconds.
            output_dir: Directory for output files.

        Returns:
            Path to the extracted WAV chunk.
        """
        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix="mnemos_audio_")

        chunk_name = f"audio_{start_seconds:.0f}_{start_seconds + duration_seconds:.0f}.wav"
        output_path = str(Path(output_dir) / chunk_name)

        cmd = [
            "ffmpeg",
            "-ss", str(start_seconds),
            "-i", video_path,
            "-t", str(duration_seconds),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(self._sample_rate),
            "-ac", str(self._channels),
            "-y",
            output_path,
        ]

        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except FileNotFoundError:
            raise RuntimeError("FFmpeg not found.")

        return output_path

    def extract_audio_chunks(
        self,
        video_path: str,
        total_duration: float,
        output_dir: str | None = None,
    ) -> list[tuple[str, float, float]]:
        """
        Extract audio in chunks for streaming transcription.

        Args:
            video_path: Path to the video file.
            total_duration: Total video duration in seconds.
            output_dir: Directory for output files.

        Returns:
            List of (chunk_path, start_time, end_time) tuples.
        """
        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix="mnemos_audio_chunks_")

        chunks: list[tuple[str, float, float]] = []
        start = 0.0

        while start < total_duration:
            duration = min(self._chunk_duration, total_duration - start)
            chunk_path = self.extract_audio_chunk(
                video_path, start, duration, output_dir
            )
            end = start + duration
            chunks.append((chunk_path, start, end))

            logger.debug(
                "Extracted audio chunk",
                extra={"start": start, "end": end, "path": chunk_path},
            )
            start = end

        logger.info(
            "Audio chunking complete",
            extra={"total_chunks": len(chunks), "total_duration": total_duration},
        )
        return chunks

    @staticmethod
    def check_ffmpeg_available() -> bool:
        """Check if FFmpeg is available on the system PATH."""
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
