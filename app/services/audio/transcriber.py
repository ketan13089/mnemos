"""
Speech-to-text transcription using faster-whisper.

Produces word-level timestamps, language detection, and confidence scores.
Supports both batch (full file) and streaming (chunk-by-chunk) modes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.config import DeviceType, Settings

logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    """A single transcription segment with timing information."""
    text: str
    start: float  # seconds
    end: float  # seconds
    confidence: float  # average log probability
    words: list[dict[str, Any]] = field(default_factory=list)
    language: str = "en"


@dataclass
class TranscriptResult:
    """Complete transcription result for an audio file or chunk."""
    segments: list[TranscriptSegment]
    full_text: str
    language: str
    duration: float
    audio_path: str

    @property
    def word_count(self) -> int:
        """Total number of words transcribed."""
        return sum(len(s.words) for s in self.segments)


class Transcriber:
    """
    Speech-to-text engine using faster-whisper (CTranslate2).

    Optimized for RTX 3050 4GB VRAM:
      - Uses base.en model (~140MB VRAM)
      - Float16 on GPU, int8 on CPU
      - VAD filter to skip silence
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None
        self._model_size = settings.whisper.model_size
        self._beam_size = settings.whisper.beam_size
        self._vad_filter = settings.whisper.vad_filter
        self._vad_parameters = settings.whisper.vad_parameters

        # Determine device and compute type
        if settings.whisper.device == DeviceType.AUTO:
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = settings.whisper.device.value

        self._compute_type = "float16" if self._device == "cuda" else "int8"

    def _ensure_model(self) -> None:
        """Lazy-load the Whisper model on first use."""
        if self._model is not None:
            return

        from faster_whisper import WhisperModel

        logger.info(
            "Loading Whisper model",
            extra={
                "model_size": self._model_size,
                "device": self._device,
                "compute_type": self._compute_type,
            },
        )

        self._model = WhisperModel(
            self._model_size,
            device=self._device,
            compute_type=self._compute_type,
        )
        logger.info("Whisper model loaded")

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        time_offset: float = 0.0,
    ) -> TranscriptResult:
        """
        Transcribe an audio file.

        Args:
            audio_path: Path to WAV audio file.
            language: Force language (e.g., 'en'). None for auto-detect.
            time_offset: Offset to add to all timestamps (for chunked processing).

        Returns:
            TranscriptResult with segments, full text, and metadata.
        """
        self._ensure_model()
        assert self._model is not None

        logger.info(
            "Transcribing audio",
            extra={"audio_path": audio_path, "time_offset": time_offset},
        )

        segments_iter, info = self._model.transcribe(
            audio_path,
            language=language,
            beam_size=self._beam_size,
            vad_filter=self._vad_filter,
            vad_parameters=self._vad_parameters,
            word_timestamps=True,
        )

        segments: list[TranscriptSegment] = []
        full_text_parts: list[str] = []

        for seg in segments_iter:
            # Build word list with timestamps
            words = []
            if seg.words:
                for w in seg.words:
                    words.append({
                        "word": w.word,
                        "start": w.start + time_offset,
                        "end": w.end + time_offset,
                        "probability": w.probability,
                    })

            segment = TranscriptSegment(
                text=seg.text.strip(),
                start=seg.start + time_offset,
                end=seg.end + time_offset,
                confidence=seg.avg_logprob,
                words=words,
                language=info.language,
            )
            segments.append(segment)
            full_text_parts.append(seg.text.strip())

        full_text = " ".join(full_text_parts)

        result = TranscriptResult(
            segments=segments,
            full_text=full_text,
            language=info.language,
            duration=info.duration,
            audio_path=audio_path,
        )

        logger.info(
            "Transcription complete",
            extra={
                "segments": len(segments),
                "words": result.word_count,
                "language": info.language,
                "duration": f"{info.duration:.1f}s",
            },
        )

        return result

    def transcribe_chunks(
        self,
        audio_chunks: list[tuple[str, float, float]],
        language: str | None = None,
    ) -> TranscriptResult:
        """
        Transcribe multiple audio chunks and merge results.

        Args:
            audio_chunks: List of (chunk_path, start_time, end_time).
            language: Force language.

        Returns:
            Merged TranscriptResult with continuous timestamps.
        """
        all_segments: list[TranscriptSegment] = []
        total_duration = 0.0

        for chunk_path, start_time, end_time in audio_chunks:
            result = self.transcribe(chunk_path, language=language, time_offset=start_time)
            all_segments.extend(result.segments)
            total_duration = max(total_duration, end_time)

        full_text = " ".join(s.text for s in all_segments)

        return TranscriptResult(
            segments=all_segments,
            full_text=full_text,
            language=language or "en",
            duration=total_duration,
            audio_path="merged",
        )

    def get_transcript_at_time(
        self,
        result: TranscriptResult,
        start_time: float,
        end_time: float,
    ) -> str:
        """Extract transcript text within a specific time range."""
        parts = []
        for seg in result.segments:
            if seg.end >= start_time and seg.start <= end_time:
                parts.append(seg.text)
        return " ".join(parts)

    def unload_model(self) -> None:
        """Unload the model to free VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Whisper model unloaded")
