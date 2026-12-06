"""
Chunk builder that segments fused events into semantic chunks.

Supports time-based, scene-change, and hybrid chunking strategies.
Each chunk aggregates events into a searchable unit with metadata.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.config import ChunkStrategy, Settings
from app.services.fusion.event_builder import FusedEvent

logger = logging.getLogger(__name__)


@dataclass
class SemanticChunk:
    """A semantic chunk aggregating multiple events."""
    chunk_index: int
    start_time: float
    end_time: float
    events: list[FusedEvent] = field(default_factory=list)
    transcript: str = ""
    objects: list[str] = field(default_factory=list)
    ocr_texts: list[str] = field(default_factory=list)
    caption: str = ""
    summary: str = ""
    speaker: str | None = None
    scene_type: str | None = None
    chunk_type: str = "time"

    def to_text(self) -> str:
        """Convert chunk to searchable text for embedding."""
        parts = []
        if self.transcript:
            parts.append(f"Transcript: {self.transcript}")
        if self.caption:
            parts.append(f"Scene: {self.caption}")
        if self.objects:
            parts.append(f"Objects visible: {', '.join(self.objects)}")
        if self.ocr_texts:
            parts.append(f"Text on screen: {' | '.join(self.ocr_texts)}")
        if self.speaker:
            parts.append(f"Speaker: {self.speaker}")
        return " ".join(parts) if parts else "No content detected."

    @property
    def duration(self) -> float:
        """Duration of the chunk in seconds."""
        return self.end_time - self.start_time

    def to_metadata(self, video_id: str) -> dict[str, Any]:
        """Generate metadata dict for vector store."""
        return {
            "video_id": video_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "objects": ", ".join(self.objects) if self.objects else "",
            "speaker": self.speaker or "",
            "scene_type": self.scene_type or "",
            "chunk_type": self.chunk_type,
            "duration": self.duration,
            "has_transcript": bool(self.transcript),
            "has_ocr": bool(self.ocr_texts),
        }


class ChunkBuilder:
    """
    Builds semantic chunks from fused events.

    Strategies:
      - TIME: Fixed-duration chunks (e.g., 30 seconds)
      - SCENE: Chunks split at scene changes
      - HYBRID: Time-based with scene-change boundaries
    """

    def __init__(self, settings: Settings) -> None:
        self._strategy = settings.chunking.strategy
        self._time_duration = settings.chunking.time_duration_seconds
        self._min_duration = settings.chunking.min_chunk_duration
        self._max_duration = settings.chunking.max_chunk_duration
        self._overlap = settings.chunking.overlap_seconds

    def build_chunks(
        self,
        events: list[FusedEvent],
        strategy: ChunkStrategy | None = None,
    ) -> list[SemanticChunk]:
        """
        Build chunks from events using the configured strategy.

        Args:
            events: List of FusedEvent objects (sorted by timestamp).
            strategy: Override the configured strategy.

        Returns:
            List of SemanticChunk objects.
        """
        if not events:
            return []

        active_strategy = strategy or self._strategy

        if active_strategy == ChunkStrategy.TIME:
            chunks = self._build_time_chunks(events)
        elif active_strategy == ChunkStrategy.SCENE:
            chunks = self._build_scene_chunks(events)
        elif active_strategy == ChunkStrategy.HYBRID:
            chunks = self._build_hybrid_chunks(events)
        else:
            chunks = self._build_time_chunks(events)

        logger.info(
            "Chunk building complete",
            extra={
                "strategy": active_strategy.value,
                "events": len(events),
                "chunks": len(chunks),
            },
        )

        return chunks

    def _build_time_chunks(self, events: list[FusedEvent]) -> list[SemanticChunk]:
        """Build fixed-duration time-based chunks."""
        if not events:
            return []

        chunks: list[SemanticChunk] = []
        start_time = events[0].timestamp_start
        end_time = events[-1].timestamp_end
        chunk_idx = 0

        current_start = start_time
        while current_start < end_time:
            current_end = min(current_start + self._time_duration, end_time)

            # Collect events in this time window
            chunk_events = [
                e for e in events
                if e.timestamp_start >= current_start and e.timestamp_start < current_end
            ]

            if chunk_events:
                chunk = self._aggregate_events(chunk_events, chunk_idx, current_start, current_end)
                chunk.chunk_type = "time"
                chunks.append(chunk)
                chunk_idx += 1

            if current_end >= end_time:
                break

            current_start = current_end - self._overlap

        return chunks

    def _build_scene_chunks(self, events: list[FusedEvent]) -> list[SemanticChunk]:
        """Build chunks split at scene change boundaries."""
        if not events:
            return []

        chunks: list[SemanticChunk] = []
        chunk_idx = 0
        current_events: list[FusedEvent] = [events[0]]

        for i in range(1, len(events)):
            event = events[i]
            current_duration = event.timestamp_end - current_events[0].timestamp_start

            # Check for scene boundary (caption change) or max duration
            caption_changed = (
                event.caption and current_events[-1].caption
                and event.caption != current_events[-1].caption
            )
            exceeds_max = current_duration >= self._max_duration

            if caption_changed or exceeds_max:
                # Only create chunk if it meets minimum duration
                if len(current_events) > 0:
                    chunk = self._aggregate_events(
                        current_events,
                        chunk_idx,
                        current_events[0].timestamp_start,
                        current_events[-1].timestamp_end,
                    )
                    chunk.chunk_type = "scene"
                    chunks.append(chunk)
                    chunk_idx += 1

                current_events = [event]
            else:
                current_events.append(event)

        # Last chunk
        if current_events:
            chunk = self._aggregate_events(
                current_events,
                chunk_idx,
                current_events[0].timestamp_start,
                current_events[-1].timestamp_end,
            )
            chunk.chunk_type = "scene"
            chunks.append(chunk)

        return chunks

    def _build_hybrid_chunks(self, events: list[FusedEvent]) -> list[SemanticChunk]:
        """Build time-based chunks that respect scene boundaries."""
        if not events:
            return []

        chunks: list[SemanticChunk] = []
        chunk_idx = 0
        current_events: list[FusedEvent] = [events[0]]

        for i in range(1, len(events)):
            event = events[i]
            current_duration = event.timestamp_end - current_events[0].timestamp_start

            caption_changed = (
                event.caption and current_events[-1].caption
                and event.caption != current_events[-1].caption
            )

            # Split on time boundary OR scene change
            should_split = (
                current_duration >= self._time_duration
                or (caption_changed and current_duration >= self._min_duration)
            )

            if should_split:
                chunk = self._aggregate_events(
                    current_events,
                    chunk_idx,
                    current_events[0].timestamp_start,
                    current_events[-1].timestamp_end,
                )
                chunk.chunk_type = "hybrid"
                chunks.append(chunk)
                chunk_idx += 1
                current_events = [event]
            else:
                current_events.append(event)

        # Last chunk
        if current_events:
            chunk = self._aggregate_events(
                current_events,
                chunk_idx,
                current_events[0].timestamp_start,
                current_events[-1].timestamp_end,
            )
            chunk.chunk_type = "hybrid"
            chunks.append(chunk)

        return chunks

    @staticmethod
    def _aggregate_events(
        events: list[FusedEvent],
        chunk_index: int,
        start_time: float,
        end_time: float,
    ) -> SemanticChunk:
        """Aggregate multiple events into a single chunk."""
        # Combine transcripts
        transcripts = [e.transcript for e in events if e.transcript]
        transcript = " ".join(transcripts)

        # Deduplicate objects
        all_objects: set[str] = set()
        for e in events:
            all_objects.update(e.object_names)

        # Combine OCR texts (deduplicated)
        all_ocr: set[str] = set()
        for e in events:
            all_ocr.update(e.ocr_texts)

        # Use the most detailed caption (longest)
        captions = [e.caption for e in events if e.caption]
        best_caption = max(captions, key=len) if captions else ""

        # Most common speaker
        speakers = [e.speaker for e in events if e.speaker]
        speaker = max(set(speakers), key=speakers.count) if speakers else None

        return SemanticChunk(
            chunk_index=chunk_index,
            start_time=start_time,
            end_time=end_time,
            events=events,
            transcript=transcript,
            objects=sorted(all_objects),
            ocr_texts=sorted(all_ocr),
            caption=best_caption,
            speaker=speaker,
        )
