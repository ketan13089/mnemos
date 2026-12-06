"""
Chunk summarization via Ollama LLM.

Generates concise summaries for each chunk and extracts keywords.
"""

from __future__ import annotations

import logging

from app.services.llm.ollama_client import OllamaClient
from app.services.llm.prompt_templates import (
    KEYWORD_EXTRACTION_PROMPT,
    SUMMARIZE_SYSTEM_PROMPT,
    SUMMARIZE_USER_TEMPLATE,
)

logger = logging.getLogger(__name__)


class Summarizer:
    """
    Generates summaries and keywords for semantic chunks using local LLM.

    Uses Ollama for inference. Handles failures gracefully with fallback
    summaries constructed from available metadata.
    """

    def __init__(self, ollama_client: OllamaClient) -> None:
        self._llm = ollama_client

    async def summarize_chunk(
        self,
        transcript: str = "",
        caption: str = "",
        objects: list[str] | None = None,
        ocr_texts: list[str] | None = None,
        speaker: str | None = None,
        start_time: float = 0.0,
        end_time: float = 0.0,
    ) -> str:
        """
        Generate a concise summary for a chunk.

        Args:
            transcript: Chunk transcript text.
            caption: Scene description.
            objects: Detected object names.
            ocr_texts: OCR text detections.
            speaker: Speaker label.
            start_time: Chunk start time (seconds).
            end_time: Chunk end time (seconds).

        Returns:
            Summary string.
        """
        # Format time as MM:SS
        start_str = f"{int(start_time // 60):02d}:{int(start_time % 60):02d}"
        end_str = f"{int(end_time // 60):02d}:{int(end_time % 60):02d}"

        prompt = SUMMARIZE_USER_TEMPLATE.format(
            start_time=start_str,
            end_time=end_str,
            transcript=transcript or "No speech detected.",
            caption=caption or "No scene description.",
            objects=", ".join(objects) if objects else "None detected.",
            ocr_texts=" | ".join(ocr_texts) if ocr_texts else "No text on screen.",
            speaker=speaker or "Unknown",
        )

        try:
            summary = await self._llm.generate(
                prompt=prompt,
                system_prompt=SUMMARIZE_SYSTEM_PROMPT,
                temperature=0.1,
                max_tokens=200,
            )
            return summary.strip()
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return self._fallback_summary(
                transcript, caption, objects, speaker, start_str, end_str
            )

    async def extract_keywords(self, content: str) -> list[str]:
        """
        Extract keywords from chunk content.

        Args:
            content: Combined text content of the chunk.

        Returns:
            List of keyword strings.
        """
        if not content.strip():
            return []

        prompt = KEYWORD_EXTRACTION_PROMPT.format(content=content[:1000])

        try:
            result = await self._llm.generate(
                prompt=prompt,
                temperature=0.0,
                max_tokens=100,
            )
            keywords = [k.strip() for k in result.split(",") if k.strip()]
            return keywords[:8]  # Cap at 8 keywords
        except Exception as e:
            logger.error(f"Keyword extraction failed: {e}")
            return []

    async def summarize_multiple_chunks(
        self, chunk_summaries: list[str], level: str = "5min"
    ) -> str:
        """
        Create a higher-level summary from multiple chunk summaries.

        Used for hierarchical memory (5-min, 15-min, hourly summaries).

        Args:
            chunk_summaries: List of individual chunk summaries.
            level: Summary level label.

        Returns:
            Consolidated summary string.
        """
        from app.services.llm.prompt_templates import (
            MEMORY_SUMMARIZE_SYSTEM_PROMPT,
            MEMORY_SUMMARIZE_USER_TEMPLATE,
        )

        combined = "\n\n".join(
            f"- {s}" for s in chunk_summaries if s.strip()
        )

        prompt = MEMORY_SUMMARIZE_USER_TEMPLATE.format(
            level=level,
            chunk_summaries=combined,
        )

        try:
            summary = await self._llm.generate(
                prompt=prompt,
                system_prompt=MEMORY_SUMMARIZE_SYSTEM_PROMPT,
                temperature=0.1,
                max_tokens=400,
            )
            return summary.strip()
        except Exception as e:
            logger.error(f"Memory summarization failed: {e}")
            return " ".join(chunk_summaries[:3])

    @staticmethod
    def _fallback_summary(
        transcript: str,
        caption: str,
        objects: list[str] | None,
        speaker: str | None,
        start: str,
        end: str,
    ) -> str:
        """Generate a basic summary when LLM is unavailable."""
        parts = [f"[{start}-{end}]"]
        if speaker:
            parts.append(f"{speaker} speaking.")
        if transcript:
            words = transcript.split()[:20]
            parts.append(" ".join(words) + ("..." if len(transcript.split()) > 20 else ""))
        if caption:
            parts.append(caption)
        if objects:
            parts.append(f"Objects: {', '.join(objects[:5])}")
        return " ".join(parts)
