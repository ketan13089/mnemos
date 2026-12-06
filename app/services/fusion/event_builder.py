"""
Event builder that merges outputs from all AI modalities.

Fuses transcript, object detections, OCR text, and scene captions
into unified Event objects at each timestamp.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from app.services.audio.transcriber import TranscriptResult
from app.services.vision.object_detector import DetectionResult
from app.services.vision.ocr_engine import OCRResult

logger = logging.getLogger(__name__)


@dataclass
class FusedEvent:
    """A single timestamped event combining all modality outputs."""
    timestamp_start: float
    timestamp_end: float
    transcript: str = ""
    objects: list[dict[str, Any]] = field(default_factory=list)
    object_names: list[str] = field(default_factory=list)
    ocr_texts: list[str] = field(default_factory=list)
    caption: str = ""
    speaker: str | None = None
    scene_type: str | None = None
    bounding_boxes: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0

    def to_text(self) -> str:
        """Convert event to a searchable text representation."""
        parts = []
        if self.transcript:
            parts.append(f"Transcript: {self.transcript}")
        if self.caption:
            parts.append(f"Scene: {self.caption}")
        if self.object_names:
            parts.append(f"Objects: {', '.join(self.object_names)}")
        if self.ocr_texts:
            parts.append(f"Text on screen: {' | '.join(self.ocr_texts)}")
        if self.speaker:
            parts.append(f"Speaker: {self.speaker}")
        return " | ".join(parts) if parts else ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary for storage."""
        return {
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "transcript": self.transcript,
            "objects": self.objects,
            "ocr_texts": self.ocr_texts,
            "caption": self.caption,
            "speaker": self.speaker,
            "scene_type": self.scene_type,
            "bounding_boxes": self.bounding_boxes,
            "confidence": self.confidence,
        }


class EventBuilder:
    """
    Merges multi-modal AI outputs into unified FusedEvent objects.

    Aligns transcript segments, object detections, OCR results, and captions
    by timestamp to produce a complete picture of what's happening at each moment.
    """

    def build_events(
        self,
        frame_timestamps: list[float],
        transcript: TranscriptResult | None = None,
        detections: list[DetectionResult] | None = None,
        ocr_results: list[OCRResult] | None = None,
        captions: list[str] | None = None,
        speaker_labels: dict[float, str] | None = None,
        time_window: float = 1.0,
    ) -> list[FusedEvent]:
        """
        Build fused events from all pipeline outputs.

        Aligns data by timestamp. Each frame timestamp becomes an event,
        with transcript data pulled from overlapping time windows.

        Args:
            frame_timestamps: List of frame timestamps (seconds).
            transcript: Transcription result with segments.
            detections: Object detection results per frame.
            ocr_results: OCR results per frame.
            captions: Scene captions per frame.
            speaker_labels: Mapping of timestamp → speaker label.
            time_window: Window size for transcript alignment (seconds).

        Returns:
            List of FusedEvent objects.
        """
        events: list[FusedEvent] = []

        for idx, ts in enumerate(frame_timestamps):
            event = FusedEvent(
                timestamp_start=ts,
                timestamp_end=ts + time_window,
            )

            # Align transcript
            if transcript:
                event.transcript = self._get_transcript_at_time(
                    transcript, ts, ts + time_window
                )

            # Align object detections
            if detections and idx < len(detections):
                det_result = detections[idx]
                event.objects = [
                    {
                        "class": d.class_name,
                        "confidence": round(d.confidence, 3),
                        "bbox": d.bbox,
                    }
                    for d in det_result.detections
                ]
                event.object_names = det_result.object_names
                event.bounding_boxes = [
                    {"class": d.class_name, "bbox": d.bbox}
                    for d in det_result.detections
                ]
                if det_result.detections:
                    event.confidence = sum(
                        d.confidence for d in det_result.detections
                    ) / len(det_result.detections)

            # Align OCR
            if ocr_results and idx < len(ocr_results):
                event.ocr_texts = ocr_results[idx].text_list

            # Align captions
            if captions and idx < len(captions):
                event.caption = captions[idx]

            # Assign speaker
            if speaker_labels:
                closest_ts = min(speaker_labels.keys(), key=lambda t: abs(t - ts), default=None)
                if closest_ts is not None and abs(closest_ts - ts) <= time_window:
                    event.speaker = speaker_labels[closest_ts]

            events.append(event)

        logger.info(
            "Event fusion complete",
            extra={
                "events": len(events),
                "with_transcript": sum(1 for e in events if e.transcript),
                "with_objects": sum(1 for e in events if e.object_names),
                "with_ocr": sum(1 for e in events if e.ocr_texts),
                "with_caption": sum(1 for e in events if e.caption),
            },
        )

        return events

    @staticmethod
    def _get_transcript_at_time(
        transcript: TranscriptResult,
        start: float,
        end: float,
    ) -> str:
        """Extract transcript text overlapping a time window."""
        parts = []
        for seg in transcript.segments:
            if seg.end >= start and seg.start <= end:
                parts.append(seg.text)
        return " ".join(parts)
