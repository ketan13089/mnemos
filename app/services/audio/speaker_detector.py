"""
Basic speaker change detection using audio energy analysis.

Simple heuristic-based approach (not full diarization) that detects
significant pauses in speech as potential speaker boundaries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.services.audio.transcriber import TranscriptResult

logger = logging.getLogger(__name__)


@dataclass
class SpeakerTurn:
    """A detected speaker turn."""
    speaker_label: str  # "Speaker 1", "Speaker 2", etc.
    start: float
    end: float
    text: str


class SpeakerDetector:
    """
    Simple speaker change detection based on transcript gaps.

    Uses silence duration between segments to infer speaker changes.
    This is a lightweight alternative to full diarization models.
    """

    def __init__(self, min_silence_gap: float = 1.5) -> None:
        """
        Args:
            min_silence_gap: Minimum silence duration (seconds) to consider
                             as a speaker change. Default 1.5s.
        """
        self._min_silence_gap = min_silence_gap

    def detect_speaker_turns(
        self, transcript: TranscriptResult
    ) -> list[SpeakerTurn]:
        """
        Detect speaker turns from transcript segments.

        Infers speaker changes based on significant pauses between
        segments. Labels speakers as "Speaker 1", "Speaker 2", etc.

        Args:
            transcript: Transcription result with segments.

        Returns:
            List of SpeakerTurn objects.
        """
        if not transcript.segments:
            return []

        turns: list[SpeakerTurn] = []
        current_speaker_idx = 1
        current_start = transcript.segments[0].start
        current_texts: list[str] = [transcript.segments[0].text]
        prev_end = transcript.segments[0].end

        for seg in transcript.segments[1:]:
            gap = seg.start - prev_end

            if gap >= self._min_silence_gap:
                # Speaker change detected
                turns.append(SpeakerTurn(
                    speaker_label=f"Speaker {current_speaker_idx}",
                    start=current_start,
                    end=prev_end,
                    text=" ".join(current_texts),
                ))

                # Alternate between two speakers (simple heuristic)
                current_speaker_idx = (current_speaker_idx % 2) + 1
                current_start = seg.start
                current_texts = [seg.text]
            else:
                current_texts.append(seg.text)

            prev_end = seg.end

        # Add the last turn
        if current_texts:
            turns.append(SpeakerTurn(
                speaker_label=f"Speaker {current_speaker_idx}",
                start=current_start,
                end=prev_end,
                text=" ".join(current_texts),
            ))

        logger.info(
            "Speaker detection complete",
            extra={
                "turns": len(turns),
                "speakers": len(set(t.speaker_label for t in turns)),
            },
        )

        return turns

    def get_speaker_at_time(
        self, turns: list[SpeakerTurn], timestamp: float
    ) -> str | None:
        """Get the speaker label active at a given timestamp."""
        for turn in turns:
            if turn.start <= timestamp <= turn.end:
                return turn.speaker_label
        return None
