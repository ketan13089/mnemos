"""
SQLAlchemy ORM models for MNEMOS metadata storage.

Tables: Video, Event, Chunk, Summary, Session
All use UUID primary keys and store timestamps as floats (seconds from video start).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""
    pass


def generate_uuid() -> str:
    """Generate a new UUID4 string."""
    return str(uuid.uuid4())


def utc_now() -> datetime:
    """Get current UTC timestamp."""
    return datetime.now(UTC)


class Video(Base):
    """A video source being processed."""

    __tablename__ = "videos"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    source_type: Mapped[str] = mapped_column(String(20), nullable=False)  # file, webcam, rtsp, youtube
    source_uri: Mapped[str] = mapped_column(String(2000), nullable=False)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="processing")  # processing, completed, failed
    current_stage: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    # Relationships
    events: Mapped[list[Event]] = relationship(back_populates="video", cascade="all, delete-orphan")
    chunks: Mapped[list[Chunk]] = relationship(back_populates="video", cascade="all, delete-orphan")
    summaries: Mapped[list[Summary]] = relationship(back_populates="video", cascade="all, delete-orphan")
    sessions: Mapped[list[Session]] = relationship(back_populates="video", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Video(id={self.id!r}, filename={self.filename!r}, status={self.status!r})>"


class Event(Base):
    """
    A single timestamped event combining all modality outputs.
    One event per processed frame/audio segment.
    """

    __tablename__ = "events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    video_id: Mapped[str] = mapped_column(String(36), ForeignKey("videos.id"), nullable=False)
    timestamp_start: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp_end: Mapped[float] = mapped_column(Float, nullable=False)
    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    objects: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    ocr_texts: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    speaker: Mapped[str | None] = mapped_column(String(200), nullable=True)
    scene_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    bounding_boxes: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    # Relationships
    video: Mapped[Video] = relationship(back_populates="events")

    __table_args__ = (
        Index("ix_events_video_timestamp", "video_id", "timestamp_start"),
        Index("ix_events_speaker", "speaker"),
    )

    def __repr__(self) -> str:
        return f"<Event(id={self.id!r}, ts={self.timestamp_start:.1f}-{self.timestamp_end:.1f})>"


class Chunk(Base):
    """
    A semantic chunk aggregating multiple events over a time window.
    Contains combined transcript, objects, OCR, caption, and summary.
    """

    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    video_id: Mapped[str] = mapped_column(String(36), ForeignKey("videos.id"), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    objects: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    ocr_texts: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    keywords: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    speaker: Mapped[str | None] = mapped_column(String(200), nullable=True)
    scene_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    chunk_type: Mapped[str] = mapped_column(String(20), default="time")  # time, scene, event
    embedding_id: Mapped[str | None] = mapped_column(String(100), nullable=True)  # ChromaDB ref
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    # Relationships
    video: Mapped[Video] = relationship(back_populates="chunks")

    __table_args__ = (
        Index("ix_chunks_video_time", "video_id", "start_time"),
        Index("ix_chunks_speaker", "speaker"),
        Index("ix_chunks_type", "chunk_type"),
    )

    def __repr__(self) -> str:
        return (
            f"<Chunk(id={self.id!r}, idx={self.chunk_index}, "
            f"time={self.start_time:.1f}-{self.end_time:.1f})>"
        )


class Summary(Base):
    """Hierarchical summaries at different time granularities."""

    __tablename__ = "summaries"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    video_id: Mapped[str] = mapped_column(String(36), ForeignKey("videos.id"), nullable=False)
    level: Mapped[str] = mapped_column(String(20), nullable=False)  # 5min, 15min, 60min, full
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_id: Mapped[str | None] = mapped_column(String(100), nullable=True)  # ChromaDB ref
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    # Relationships
    video: Mapped[Video] = relationship(back_populates="summaries")

    __table_args__ = (
        Index("ix_summaries_video_level", "video_id", "level"),
    )

    def __repr__(self) -> str:
        return f"<Summary(id={self.id!r}, level={self.level!r}, time={self.start_time:.1f}-{self.end_time:.1f})>"


class Session(Base):
    """A processing session for a video."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    video_id: Mapped[str] = mapped_column(String(36), ForeignKey("videos.id"), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_chunks: Mapped[int] = mapped_column(Integer, default=0)
    total_events: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="active")  # active, paused, completed

    # Relationships
    video: Mapped[Video] = relationship(back_populates="sessions")

    def __repr__(self) -> str:
        return f"<Session(id={self.id!r}, status={self.status!r})>"
