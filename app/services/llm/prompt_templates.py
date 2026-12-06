"""
Prompt templates for RAG question answering and summarization.

All prompts enforce grounded answers with timestamp citations
and explicit "I don't know" fallback when context is insufficient.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# RAG Question Answering
# ---------------------------------------------------------------------------

RAG_SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions about video content.
You are given context extracted from a video, including transcripts, scene descriptions,
detected objects, and on-screen text (OCR).

RULES:
1. Answer ONLY based on the provided context. Do NOT make up information.
2. If the context does not contain enough information to answer, respond with:
   "I don't have enough information from the video to answer that question."
3. Always cite the timestamp ranges when referencing specific moments.
4. Be concise and factual.
5. Use the format [MM:SS - MM:SS] for timestamp citations.
"""

RAG_USER_TEMPLATE = """Based on the following video context, answer the question.

=== VIDEO CONTEXT ===
{context}
=== END CONTEXT ===

Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# Chunk Summarization
# ---------------------------------------------------------------------------

SUMMARIZE_SYSTEM_PROMPT = """You are a concise summarizer for video content.
Summarize the provided video segment in 1-3 sentences.
Focus on: who is speaking, what they're saying, what's happening visually,
and any important text visible on screen.
Be factual and specific. Do not add interpretations."""

SUMMARIZE_USER_TEMPLATE = """Summarize this video segment ({start_time} - {end_time}):

Transcript: {transcript}
Scene Description: {caption}
Detected Objects: {objects}
On-screen Text: {ocr_texts}
Speaker: {speaker}

Concise Summary:"""


# ---------------------------------------------------------------------------
# Hierarchical Memory Summarization
# ---------------------------------------------------------------------------

MEMORY_SUMMARIZE_SYSTEM_PROMPT = """You are a video analyst creating a rolling summary.
Combine the provided chunk summaries into a cohesive overview.
Preserve key details: speaker names, topics, important visual elements.
Keep it concise but comprehensive."""

MEMORY_SUMMARIZE_USER_TEMPLATE = """Create a {level} summary from these video segments:

{chunk_summaries}

Summary:"""


# ---------------------------------------------------------------------------
# Keyword Extraction
# ---------------------------------------------------------------------------

KEYWORD_EXTRACTION_PROMPT = """Extract 3-8 important keywords or key phrases from this video segment.
Return them as a comma-separated list. Focus on: topics, people, objects, actions, and locations.

Content: {content}

Keywords:"""


from typing import Any

def format_context_for_rag(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks as context string for the RAG prompt."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        start = chunk.get("start_time", 0)
        end = chunk.get("end_time", 0)

        # Convert seconds to MM:SS
        start_str = f"{int(start // 60):02d}:{int(start % 60):02d}"
        end_str = f"{int(end // 60):02d}:{int(end % 60):02d}"

        section = f"[Segment {i}: {start_str} - {end_str}]\n"

        if chunk.get("transcript"):
            section += f"Transcript: {chunk['transcript']}\n"
        if chunk.get("caption"):
            section += f"Scene: {chunk['caption']}\n"
        if chunk.get("objects"):
            obj_str = chunk["objects"] if isinstance(chunk["objects"], str) else ", ".join(chunk["objects"])
            section += f"Objects: {obj_str}\n"
        if chunk.get("ocr_texts"):
            ocr_str = chunk["ocr_texts"] if isinstance(chunk["ocr_texts"], str) else " | ".join(chunk["ocr_texts"])
            section += f"On-screen Text: {ocr_str}\n"
        if chunk.get("speaker"):
            section += f"Speaker: {chunk['speaker']}\n"
        if chunk.get("summary"):
            section += f"Summary: {chunk['summary']}\n"

        parts.append(section)

    return "\n".join(parts)
