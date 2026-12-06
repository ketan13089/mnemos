"""
SQLite metadata store providing CRUD operations for all entities.

Uses SQLAlchemy async sessions for non-blocking database access.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, func, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.storage.models import Base, Chunk, Event, Summary, Video
from app.storage.models import Session as SessionModel

logger = logging.getLogger(__name__)


class MetadataStore:
    """
    CRUD interface for SQLite metadata storage.

    Manages Video, Event, Chunk, Summary, and Session records.
    Uses synchronous SQLAlchemy (SQLite doesn't benefit much from async).
    """

    def __init__(self, settings: Settings) -> None:
        db_path = Path(settings.sqlite.database_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        self._engine = create_engine(
            f"sqlite:///{db_path}",
            echo=settings.sqlite.echo,
            connect_args={"check_same_thread": False},
        )
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)

        # Create tables
        Base.metadata.create_all(self._engine)
        logger.info("MetadataStore initialized", extra={"db_path": str(db_path)})

        # Create FTS5 virtual table for full-text search
        self._create_fts_tables()

    def _create_fts_tables(self) -> None:
        """Create FTS5 virtual tables for full-text search on transcripts and OCR."""
        with self._engine.connect() as conn:
            conn.execute(text("""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id,
                    transcript,
                    summary,
                    caption,
                    content='chunks',
                    content_rowid='rowid'
                )
            """))
            conn.commit()

    def _get_session(self) -> Session:
        """Create a new database session."""
        return self._session_factory()

    # -----------------------------------------------------------------------
    # Video CRUD
    # -----------------------------------------------------------------------

    def create_video(
        self,
        filename: str,
        source_type: str,
        source_uri: str,
        duration_seconds: float | None = None,
        fps: float | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> Video:
        """Create a new video record."""
        with self._get_session() as session:
            video = Video(
                filename=filename,
                source_type=source_type,
                source_uri=source_uri,
                duration_seconds=duration_seconds,
                fps=fps,
                width=width,
                height=height,
            )
            session.add(video)
            session.commit()
            logger.info("Created video", extra={"video_id": video.id, "video_filename": filename})
            return video

    def get_video(self, video_id: str) -> Video | None:
        """Get a video by ID."""
        with self._get_session() as session:
            return session.get(Video, video_id)  # type: ignore[no-any-return]

    def update_video_status(self, video_id: str, status: str) -> None:
        """Update a video's processing status."""
        with self._get_session() as session:
            session.execute(
                update(Video)
                .where(Video.id == video_id)
                .values(status=status, updated_at=datetime.now(UTC))
            )
            session.commit()

    def update_video_stage(self, video_id: str, stage: str) -> None:
        """Update a video's current processing stage."""
        with self._get_session() as session:
            session.execute(
                update(Video)
                .where(Video.id == video_id)
                .values(current_stage=stage, updated_at=datetime.now(UTC))
            )
            session.commit()

    def update_video_metadata(
        self,
        video_id: str,
        duration_seconds: float | None = None,
        fps: float | None = None,
        width: int | None = None,
        height: int | None = None,
        filename: str | None = None,
    ) -> None:
        """Update video metadata after analysis."""
        values: dict[str, Any] = {"updated_at": datetime.now(UTC)}
        if duration_seconds is not None:
            values["duration_seconds"] = duration_seconds
        if fps is not None:
            values["fps"] = fps
        if width is not None:
            values["width"] = width
        if height is not None:
            values["height"] = height
        if filename is not None:
            values["filename"] = filename

        with self._get_session() as session:
            session.execute(update(Video).where(Video.id == video_id).values(**values))
            session.commit()

    def list_videos(self, status: str | None = None) -> list[Video]:
        """List all videos, optionally filtered by status."""
        with self._get_session() as session:
            stmt = select(Video).order_by(Video.created_at.desc())
            if status:
                stmt = stmt.where(Video.status == status)
            return list(session.scalars(stmt).all())

    # -----------------------------------------------------------------------
    # Event CRUD
    # -----------------------------------------------------------------------

    def create_event(
        self,
        video_id: str,
        timestamp_start: float,
        timestamp_end: float,
        transcript: str | None = None,
        objects: dict[str, Any] | None = None,
        ocr_texts: list[str] | None = None,
        caption: str | None = None,
        speaker: str | None = None,
        scene_type: str | None = None,
        bounding_boxes: dict[str, Any] | None = None,
        confidence: float | None = None,
    ) -> Event:
        """Create a new event record."""
        with self._get_session() as session:
            event = Event(
                video_id=video_id,
                timestamp_start=timestamp_start,
                timestamp_end=timestamp_end,
                transcript=transcript,
                objects=objects,
                ocr_texts=ocr_texts,
                caption=caption,
                speaker=speaker,
                scene_type=scene_type,
                bounding_boxes=bounding_boxes,
                confidence=confidence,
            )
            session.add(event)
            session.commit()
            return event

    def create_events_batch(self, events: list[dict[str, Any]]) -> list[Event]:
        """Batch-create events for performance."""
        with self._get_session() as session:
            event_objs = [Event(**e) for e in events]
            session.add_all(event_objs)
            session.commit()
            logger.info("Batch created events", extra={"count": len(event_objs)})
            return event_objs

    def get_events_for_video(
        self,
        video_id: str,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> list[Event]:
        """Get events for a video, optionally within a time range."""
        with self._get_session() as session:
            stmt = (
                select(Event)
                .where(Event.video_id == video_id)
                .order_by(Event.timestamp_start)
            )
            if start_time is not None:
                stmt = stmt.where(Event.timestamp_start >= start_time)
            if end_time is not None:
                stmt = stmt.where(Event.timestamp_end <= end_time)
            return list(session.scalars(stmt).all())

    # -----------------------------------------------------------------------
    # Chunk CRUD
    # -----------------------------------------------------------------------

    def create_chunk(
        self,
        video_id: str,
        chunk_index: int,
        start_time: float,
        end_time: float,
        transcript: str | None = None,
        objects: list[str] | None = None,
        ocr_texts: list[str] | None = None,
        caption: str | None = None,
        summary: str | None = None,
        keywords: list[str] | None = None,
        speaker: str | None = None,
        scene_type: str | None = None,
        chunk_type: str = "time",
        embedding_id: str | None = None,
    ) -> Chunk:
        """Create a new chunk record."""
        with self._get_session() as session:
            chunk = Chunk(
                video_id=video_id,
                chunk_index=chunk_index,
                start_time=start_time,
                end_time=end_time,
                transcript=transcript,
                objects=objects,
                ocr_texts=ocr_texts,
                caption=caption,
                summary=summary,
                keywords=keywords,
                speaker=speaker,
                scene_type=scene_type,
                chunk_type=chunk_type,
                embedding_id=embedding_id,
            )
            session.add(chunk)
            session.commit()

            # Update FTS index
            self._index_chunk_fts(session, chunk)
            return chunk

    def _index_chunk_fts(self, session: Session, chunk: Chunk) -> None:
        """Insert chunk data into the FTS5 index."""
        try:
            session.execute(text("""
                INSERT INTO chunks_fts(chunk_id, transcript, summary, caption)
                VALUES (:chunk_id, :transcript, :summary, :caption)
            """), {
                "chunk_id": chunk.id,
                "transcript": chunk.transcript or "",
                "summary": chunk.summary or "",
                "caption": chunk.caption or "",
            })
            session.commit()
        except Exception:
            logger.debug("FTS index update skipped", exc_info=True)

    def get_chunks_for_video(
        self,
        video_id: str,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> list[Chunk]:
        """Get chunks for a video, optionally within a time range."""
        with self._get_session() as session:
            stmt = (
                select(Chunk)
                .where(Chunk.video_id == video_id)
                .order_by(Chunk.chunk_index)
            )
            if start_time is not None:
                stmt = stmt.where(Chunk.start_time >= start_time)
            if end_time is not None:
                stmt = stmt.where(Chunk.end_time <= end_time)
            return list(session.scalars(stmt).all())

    def get_chunk_by_id(self, chunk_id: str) -> Chunk | None:
        """Get a single chunk by ID."""
        with self._get_session() as session:
            return session.get(Chunk, chunk_id)  # type: ignore[no-any-return]

    def update_chunk_summary(self, chunk_id: str, summary: str, keywords: list[str] | None = None) -> None:
        """Update a chunk's summary and keywords after LLM processing."""
        with self._get_session() as session:
            values: dict[str, Any] = {"summary": summary}
            if keywords is not None:
                values["keywords"] = keywords
            session.execute(update(Chunk).where(Chunk.id == chunk_id).values(**values))
            session.commit()

    def update_chunk_embedding_id(self, chunk_id: str, embedding_id: str) -> None:
        """Link a chunk to its ChromaDB embedding."""
        with self._get_session() as session:
            session.execute(
                update(Chunk).where(Chunk.id == chunk_id).values(embedding_id=embedding_id)
            )
            session.commit()

    def search_chunks_fts(self, query: str, video_id: str | None = None) -> list[str]:
        """Full-text search on chunk transcripts, summaries, and captions. Returns chunk IDs."""
        with self._get_session() as session:
            result = session.execute(
                text("SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH :query"),
                {"query": query},
            )
            chunk_ids = [row[0] for row in result.fetchall()]

            if video_id and chunk_ids:
                # Filter by video_id via the main chunks table
                stmt = (
                    select(Chunk.id)
                    .where(Chunk.id.in_(chunk_ids))
                    .where(Chunk.video_id == video_id)
                )
                return [str(r) for r in session.scalars(stmt).all()]
            return chunk_ids

    # -----------------------------------------------------------------------
    # Summary CRUD
    # -----------------------------------------------------------------------

    def create_summary(
        self,
        video_id: str,
        level: str,
        start_time: float,
        end_time: float,
        summary_text: str,
        embedding_id: str | None = None,
    ) -> Summary:
        """Create a hierarchical summary record."""
        with self._get_session() as session:
            summary = Summary(
                video_id=video_id,
                level=level,
                start_time=start_time,
                end_time=end_time,
                summary_text=summary_text,
                embedding_id=embedding_id,
            )
            session.add(summary)
            session.commit()
            return summary

    def get_summaries_for_video(
        self, video_id: str, level: str | None = None
    ) -> list[Summary]:
        """Get summaries for a video, optionally filtered by level."""
        with self._get_session() as session:
            stmt = (
                select(Summary)
                .where(Summary.video_id == video_id)
                .order_by(Summary.start_time)
            )
            if level:
                stmt = stmt.where(Summary.level == level)
            return list(session.scalars(stmt).all())

    # -----------------------------------------------------------------------
    # Session CRUD
    # -----------------------------------------------------------------------

    def create_session(self, video_id: str) -> SessionModel:
        """Create a new processing session."""
        with self._get_session() as session:
            sess = SessionModel(video_id=video_id)
            session.add(sess)
            session.commit()
            return sess

    def complete_session(
        self, session_id: str, total_chunks: int, total_events: int
    ) -> None:
        """Mark a session as completed."""
        with self._get_session() as session:
            session.execute(
                update(SessionModel)
                .where(SessionModel.id == session_id)
                .values(
                    status="completed",
                    ended_at=datetime.now(UTC),
                    total_chunks=total_chunks,
                    total_events=total_events,
                )
            )
            session.commit()

    # -----------------------------------------------------------------------
    # Statistics
    # -----------------------------------------------------------------------

    def get_video_stats(self, video_id: str) -> dict[str, Any]:
        """Get processing statistics for a video."""
        with self._get_session() as session:
            event_count = session.scalar(
                select(func.count(Event.id)).where(Event.video_id == video_id)
            ) or 0
            chunk_count = session.scalar(
                select(func.count(Chunk.id)).where(Chunk.video_id == video_id)
            ) or 0
            summary_count = session.scalar(
                select(func.count(Summary.id)).where(Summary.video_id == video_id)
            ) or 0

            return {
                "video_id": video_id,
                "total_events": event_count,
                "total_chunks": chunk_count,
                "total_summaries": summary_count,
            }
