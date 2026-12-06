"""
Unit tests for the metadata store (SQLite CRUD operations).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.config import Settings
from app.storage.metadata_store import MetadataStore


@pytest.fixture
def metadata_store(tmp_path):
    """Create a MetadataStore with a temporary database."""
    settings = Settings()
    settings.sqlite.database_path = str(tmp_path / "test.db")
    return MetadataStore(settings)


class TestVideoOperations:
    """Test Video CRUD operations."""

    def test_create_video(self, metadata_store):
        video = metadata_store.create_video(
            filename="test.mp4",
            source_type="file",
            source_uri="/path/to/test.mp4",
            duration_seconds=120.0,
            fps=30.0,
            width=1920,
            height=1080,
        )
        assert video.id is not None
        assert video.filename == "test.mp4"
        assert video.status == "processing"

    def test_get_video(self, metadata_store):
        created = metadata_store.create_video(
            filename="test.mp4",
            source_type="file",
            source_uri="/path/test.mp4",
        )
        fetched = metadata_store.get_video(created.id)
        assert fetched is not None
        assert fetched.filename == "test.mp4"

    def test_update_video_status(self, metadata_store):
        video = metadata_store.create_video(
            filename="test.mp4",
            source_type="file",
            source_uri="/path/test.mp4",
        )
        metadata_store.update_video_status(video.id, "completed")
        updated = metadata_store.get_video(video.id)
        assert updated.status == "completed"

    def test_list_videos(self, metadata_store):
        metadata_store.create_video(filename="a.mp4", source_type="file", source_uri="a")
        metadata_store.create_video(filename="b.mp4", source_type="youtube", source_uri="b")

        all_videos = metadata_store.list_videos()
        assert len(all_videos) == 2


class TestChunkOperations:
    """Test Chunk CRUD operations."""

    def test_create_chunk(self, metadata_store):
        video = metadata_store.create_video(
            filename="test.mp4", source_type="file", source_uri="test"
        )
        chunk = metadata_store.create_chunk(
            video_id=video.id,
            chunk_index=0,
            start_time=0.0,
            end_time=30.0,
            transcript="Hello world",
            objects=["person", "laptop"],
            ocr_texts=["Slide 1"],
            caption="A person at a desk",
            summary="Person greets audience",
            keywords=["greeting", "person"],
            speaker="Speaker 1",
            chunk_type="time",
        )
        assert chunk.id is not None
        assert chunk.transcript == "Hello world"
        assert "person" in chunk.objects

    def test_get_chunks_for_video(self, metadata_store):
        video = metadata_store.create_video(
            filename="test.mp4", source_type="file", source_uri="test"
        )
        metadata_store.create_chunk(
            video_id=video.id, chunk_index=0,
            start_time=0.0, end_time=10.0,
        )
        metadata_store.create_chunk(
            video_id=video.id, chunk_index=1,
            start_time=10.0, end_time=20.0,
        )

        chunks = metadata_store.get_chunks_for_video(video.id)
        assert len(chunks) == 2

    def test_get_chunks_time_range(self, metadata_store):
        video = metadata_store.create_video(
            filename="test.mp4", source_type="file", source_uri="test"
        )
        metadata_store.create_chunk(
            video_id=video.id, chunk_index=0,
            start_time=0.0, end_time=10.0,
        )
        metadata_store.create_chunk(
            video_id=video.id, chunk_index=1,
            start_time=10.0, end_time=20.0,
        )

        chunks = metadata_store.get_chunks_for_video(video.id, start_time=5.0)
        assert len(chunks) == 1
        assert chunks[0].chunk_index == 1


class TestSummaryOperations:
    """Test Summary CRUD operations."""

    def test_create_summary(self, metadata_store):
        video = metadata_store.create_video(
            filename="test.mp4", source_type="file", source_uri="test"
        )
        summary = metadata_store.create_summary(
            video_id=video.id,
            level="5min",
            start_time=0.0,
            end_time=300.0,
            summary_text="A meeting discussion about deployment.",
        )
        assert summary.id is not None
        assert summary.level == "5min"

    def test_get_summaries_by_level(self, metadata_store):
        video = metadata_store.create_video(
            filename="test.mp4", source_type="file", source_uri="test"
        )
        metadata_store.create_summary(
            video_id=video.id, level="5min",
            start_time=0, end_time=300, summary_text="5min summary",
        )
        metadata_store.create_summary(
            video_id=video.id, level="15min",
            start_time=0, end_time=900, summary_text="15min summary",
        )

        five_min = metadata_store.get_summaries_for_video(video.id, level="5min")
        assert len(five_min) == 1
        assert five_min[0].summary_text == "5min summary"


class TestStatistics:
    """Test video statistics."""

    def test_get_video_stats(self, metadata_store):
        video = metadata_store.create_video(
            filename="test.mp4", source_type="file", source_uri="test"
        )
        metadata_store.create_chunk(
            video_id=video.id, chunk_index=0,
            start_time=0.0, end_time=10.0,
        )

        stats = metadata_store.get_video_stats(video.id)
        assert stats["total_chunks"] == 1
        assert stats["total_events"] == 0
