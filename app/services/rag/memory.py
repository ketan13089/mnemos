"""
Hierarchical memory manager.

Generates rolling summaries at 5-minute, 15-minute, and hourly intervals.
Embeds summaries for hierarchical retrieval: search summaries first → drill into chunks.
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import Settings
from app.services.rag.summarizer import Summarizer
from app.storage.metadata_store import MetadataStore
from app.storage.models import Chunk
from app.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Hierarchical memory for long-duration video understanding.

    Generates rolling summaries at configurable intervals and stores
    them as embeddings for efficient retrieval. Enables questions about
    both recent and distant events in long video streams.
    """

    def __init__(
        self,
        metadata_store: MetadataStore,
        vector_store: VectorStore,
        summarizer: Summarizer,
        settings: Settings,
    ) -> None:
        self._metadata_store = metadata_store
        self._vector_store = vector_store
        self._summarizer = summarizer
        self._intervals = settings.memory.summary_intervals
        self._enabled = settings.memory.enabled

    async def generate_summaries(self, video_id: str) -> list[dict[str, Any]]:
        """
        Generate hierarchical summaries for all configured intervals.

        For each interval (e.g., 5min, 15min, 60min), fetches chunks
        in that time window, summarizes them, and stores the summary
        with an embedding in the vector store.

        Args:
            video_id: Video to generate summaries for.

        Returns:
            List of created summary records.
        """
        if not self._enabled:
            return []

        chunks = self._metadata_store.get_chunks_for_video(video_id)
        if not chunks:
            logger.info("No chunks to summarize", extra={"video_id": video_id})
            return []

        # Get time range
        min_time = min(c.start_time for c in chunks)
        max_time = max(c.end_time for c in chunks)
        total_duration = max_time - min_time

        created_summaries: list[dict[str, Any]] = []

        for interval in self._intervals:
            interval_seconds = interval.duration_minutes * 60
            if total_duration < interval_seconds * 0.5:
                # Skip intervals that are too large for the video
                continue

            summaries = await self._generate_interval_summaries(
                video_id=video_id,
                chunks=chunks,
                interval_seconds=interval_seconds,
                level=interval.label,
                min_time=min_time,
                max_time=max_time,
            )
            created_summaries.extend(summaries)

        logger.info(
            "Memory summaries generated",
            extra={
                "video_id": video_id,
                "total_summaries": len(created_summaries),
            },
        )

        return created_summaries

    async def _generate_interval_summaries(
        self,
        video_id: str,
        chunks: list[Chunk],
        interval_seconds: float,
        level: str,
        min_time: float,
        max_time: float,
    ) -> list[dict[str, Any]]:
        """Generate summaries at a specific interval."""
        created: list[dict[str, Any]] = []
        current_start = min_time

        while current_start < max_time:
            current_end = min(current_start + interval_seconds, max_time)

            # Get chunks in this window
            window_chunks = [
                c for c in chunks
                if c.start_time >= current_start and c.end_time <= current_end
            ]

            if not window_chunks:
                current_start = current_end
                continue

            # Collect chunk summaries
            chunk_summaries = [
                c.summary for c in window_chunks
                if c.summary and c.summary.strip()
            ]

            if not chunk_summaries:
                # Use transcripts as fallback
                chunk_summaries = [
                    c.transcript[:200] for c in window_chunks
                    if c.transcript and c.transcript.strip()
                ]

            if not chunk_summaries:
                current_start = current_end
                continue

            # Generate consolidated summary
            summary_text = await self._summarizer.summarize_multiple_chunks(
                chunk_summaries, level
            )

            # Store in SQLite
            summary_record = self._metadata_store.create_summary(
                video_id=video_id,
                level=level,
                start_time=current_start,
                end_time=current_end,
                summary_text=summary_text,
            )

            # Store embedding in ChromaDB
            self._vector_store.add_summary(
                summary_id=summary_record.id,
                text=summary_text,
                metadata={
                    "video_id": video_id,
                    "level": level,
                    "start_time": current_start,
                    "end_time": current_end,
                },
            )

            created.append({
                "id": summary_record.id,
                "level": level,
                "start_time": current_start,
                "end_time": current_end,
                "summary": summary_text,
            })

            logger.debug(
                f"{level} summary created",
                extra={"start": current_start, "end": current_end},
            )

            current_start = current_end

        return created
