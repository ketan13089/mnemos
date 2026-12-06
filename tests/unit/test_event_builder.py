"""
Unit tests for the event builder (fusion module).
"""

from __future__ import annotations

import pytest

from app.services.audio.transcriber import TranscriptResult, TranscriptSegment
from app.services.fusion.event_builder import EventBuilder, FusedEvent
from app.services.vision.object_detector import Detection, DetectionResult
from app.services.vision.ocr_engine import OCRDetection, OCRResult


class TestEventBuilder:
    """Test event fusion from multiple modalities."""

    def setup_method(self):
        self.builder = EventBuilder()

    def test_build_events_empty(self):
        """Empty inputs produce empty events."""
        events = self.builder.build_events(frame_timestamps=[])
        assert events == []

    def test_build_events_timestamps_only(self):
        """Events created from timestamps alone."""
        events = self.builder.build_events(
            frame_timestamps=[0.0, 1.0, 2.0]
        )
        assert len(events) == 3
        assert events[0].timestamp_start == 0.0
        assert events[1].timestamp_start == 1.0
        assert events[2].timestamp_start == 2.0

    def test_build_events_with_detections(self):
        """Events include object detection data."""
        detections = [
            DetectionResult(
                detections=[
                    Detection(class_name="person", class_id=0, confidence=0.9, bbox=[10, 20, 100, 200]),
                    Detection(class_name="laptop", class_id=63, confidence=0.8, bbox=[50, 50, 200, 150]),
                ],
                timestamp=0.0,
                frame_index=0,
            ),
        ]
        events = self.builder.build_events(
            frame_timestamps=[0.0],
            detections=detections,
        )
        assert len(events) == 1
        assert "person" in events[0].object_names
        assert "laptop" in events[0].object_names

    def test_build_events_with_transcript(self):
        """Events include transcript data aligned by time."""
        transcript = TranscriptResult(
            segments=[
                TranscriptSegment(text="Hello world", start=0.0, end=1.0, confidence=-0.5),
                TranscriptSegment(text="How are you", start=1.5, end=2.5, confidence=-0.3),
            ],
            full_text="Hello world How are you",
            language="en",
            duration=3.0,
            audio_path="test.wav",
        )
        events = self.builder.build_events(
            frame_timestamps=[0.0, 2.0],
            transcript=transcript,
        )
        assert "Hello world" in events[0].transcript
        assert "How are you" in events[1].transcript

    def test_build_events_with_ocr(self):
        """Events include OCR text."""
        ocr_results = [
            OCRResult(
                detections=[
                    OCRDetection(text="Release Plan", confidence=0.95, bbox=[]),
                ],
                timestamp=0.0,
                frame_index=0,
            ),
        ]
        events = self.builder.build_events(
            frame_timestamps=[0.0],
            ocr_results=ocr_results,
        )
        assert "Release Plan" in events[0].ocr_texts

    def test_build_events_with_captions(self):
        """Events include scene captions."""
        events = self.builder.build_events(
            frame_timestamps=[0.0, 1.0],
            captions=["A meeting room with people", "Someone presenting slides"],
        )
        assert events[0].caption == "A meeting room with people"
        assert events[1].caption == "Someone presenting slides"

    def test_fused_event_to_text(self):
        """FusedEvent produces searchable text."""
        event = FusedEvent(
            timestamp_start=0.0,
            timestamp_end=1.0,
            transcript="We deploy on Friday",
            object_names=["laptop", "projector"],
            ocr_texts=["Release Timeline"],
            caption="John presenting deployment plan",
            speaker="Speaker 1",
        )
        text = event.to_text()
        assert "We deploy on Friday" in text
        assert "laptop" in text
        assert "Release Timeline" in text
        assert "John presenting" in text


class TestChunkBuilder:
    """Test chunk building from events."""

    def test_time_based_chunking(self):
        """Time-based chunks split at fixed intervals."""
        from app.config import Settings, ChunkStrategy
        from app.services.fusion.chunk_builder import ChunkBuilder

        settings = Settings()
        settings.chunking.time_duration_seconds = 10
        settings.chunking.overlap_seconds = 0

        builder = ChunkBuilder(settings)

        events = [
            FusedEvent(
                timestamp_start=float(i),
                timestamp_end=float(i + 1),
                transcript=f"Word {i}",
            )
            for i in range(25)
        ]

        chunks = builder.build_chunks(events, strategy=ChunkStrategy.TIME)
        assert len(chunks) >= 2
        assert chunks[0].start_time == 0.0
        assert all(c.chunk_type == "time" for c in chunks)

    def test_chunk_aggregation(self):
        """Chunks aggregate objects, OCR, and transcripts from events."""
        from app.config import Settings
        from app.services.fusion.chunk_builder import ChunkBuilder

        settings = Settings()
        settings.chunking.time_duration_seconds = 100

        builder = ChunkBuilder(settings)

        events = [
            FusedEvent(
                timestamp_start=0.0,
                timestamp_end=1.0,
                transcript="Hello",
                object_names=["person", "laptop"],
                ocr_texts=["Slide 1"],
                caption="A person at desk",
            ),
            FusedEvent(
                timestamp_start=1.0,
                timestamp_end=2.0,
                transcript="World",
                object_names=["person", "phone"],
                ocr_texts=["Slide 2"],
                caption="A person with phone",
            ),
        ]

        chunks = builder.build_chunks(events)
        assert len(chunks) == 1
        chunk = chunks[0]
        assert "Hello" in chunk.transcript
        assert "World" in chunk.transcript
        assert "laptop" in chunk.objects
        assert "phone" in chunk.objects
        assert "person" in chunk.objects
        assert "Slide 1" in chunk.ocr_texts
