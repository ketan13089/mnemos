"""
RAG query API endpoints.

Supports natural language question answering, semantic search,
and chunk/timeline browsing.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.dependencies import (
    get_metadata_store,
    get_ollama_client,
    get_retriever,
)
from app.services.llm.prompt_templates import (
    RAG_SYSTEM_PROMPT,
    RAG_USER_TEMPLATE,
    format_context_for_rag,
)

router = APIRouter()
logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    """Request body for RAG queries."""
    question: str
    video_id: str | None = None
    speaker: str | None = None
    objects: list[str] | None = None
    start_time: float | None = None
    end_time: float | None = None
    top_k: int = 5
    search_type: str = "hybrid"  # semantic, keyword, hybrid


class QueryResponse(BaseModel):
    """Response for RAG queries."""
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float = 0.0
    search_type: str = "hybrid"


class SearchRequest(BaseModel):
    """Request body for semantic search (without LLM)."""
    query: str
    video_id: str | None = None
    speaker: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    top_k: int = 10


@router.post("/query", response_model=QueryResponse)
async def rag_query(request: QueryRequest) -> QueryResponse:
    """
    Ask a question about video content using RAG.

    Retrieves relevant chunks and generates an answer using the local LLM.
    """
    retriever = get_retriever()
    ollama = get_ollama_client()

    # Retrieve relevant chunks
    retrieval = await retriever.retrieve(
        query=request.question,
        video_id=request.video_id,
        speaker=request.speaker,
        objects=request.objects,
        start_time=request.start_time,
        end_time=request.end_time,
        top_k=request.top_k,
        search_type=request.search_type,
    )

    if not retrieval.results:
        return QueryResponse(
            answer="I don't have enough information from the video to answer that question.",
            sources=[],
            confidence=0.0,
            search_type=request.search_type,
        )

    # Format context for LLM
    context_chunks = []
    for r in retrieval.results:
        chunk_data = {
            "transcript": r.metadata.get("transcript", r.text),
            "caption": r.metadata.get("caption", ""),
            "objects": r.metadata.get("objects", ""),
            "ocr_texts": r.metadata.get("ocr_texts", ""),
            "speaker": r.metadata.get("speaker", ""),
            "summary": r.metadata.get("summary", ""),
            "start_time": r.metadata.get("start_time", 0),
            "end_time": r.metadata.get("end_time", 0),
        }
        context_chunks.append(chunk_data)

    context = format_context_for_rag(context_chunks)

    # Generate answer
    prompt = RAG_USER_TEMPLATE.format(
        context=context,
        question=request.question,
    )

    try:
        answer = await ollama.generate(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
        )
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        answer = (
            "I was unable to generate an answer due to a model error. "
            "Please ensure Ollama is running with a supported model."
        )

    # Build sources
    sources = [
        {
            "chunk_id": r.chunk_id,
            "score": round(r.score, 3),
            "start_time": r.metadata.get("start_time", 0),
            "end_time": r.metadata.get("end_time", 0),
            "text_preview": r.text[:200] if r.text else "",
            "source": r.source,
        }
        for r in retrieval.results
    ]

    avg_score = sum(r.score for r in retrieval.results) / len(retrieval.results)

    return QueryResponse(
        answer=answer.strip(),
        sources=sources,
        confidence=round(avg_score, 3),
        search_type=request.search_type,
    )


@router.post("/search")
async def semantic_search(request: SearchRequest) -> dict[str, Any]:
    """
    Semantic search without LLM generation.

    Returns matching chunks with scores and metadata.
    """
    retriever = get_retriever()

    retrieval = await retriever.retrieve(
        query=request.query,
        video_id=request.video_id,
        speaker=request.speaker,
        start_time=request.start_time,
        end_time=request.end_time,
        top_k=request.top_k,
        search_type="semantic",
    )

    return {
        "query": request.query,
        "total_results": retrieval.total_results,
        "results": [
            {
                "chunk_id": r.chunk_id,
                "score": round(r.score, 3),
                "text": r.text,
                "metadata": r.metadata,
            }
            for r in retrieval.results
        ],
    }


@router.get("/chunks/{video_id}")
async def get_chunks(video_id: str) -> list[dict[str, Any]]:
    """Get all chunks for a video."""
    metadata_store = get_metadata_store()
    chunks = metadata_store.get_chunks_for_video(video_id)

    if not chunks:
        raise HTTPException(status_code=404, detail=f"No chunks found for video {video_id}")

    return [
        {
            "id": c.id,
            "chunk_index": c.chunk_index,
            "start_time": c.start_time,
            "end_time": c.end_time,
            "transcript": c.transcript,
            "objects": c.objects,
            "ocr_texts": c.ocr_texts,
            "caption": c.caption,
            "summary": c.summary,
            "keywords": c.keywords,
            "speaker": c.speaker,
            "chunk_type": c.chunk_type,
        }
        for c in chunks
    ]


@router.get("/timeline/{video_id}")
async def get_timeline(video_id: str) -> dict[str, Any]:
    """Get timeline data for visualization."""
    metadata_store = get_metadata_store()
    chunks = metadata_store.get_chunks_for_video(video_id)
    video = metadata_store.get_video(video_id)

    if not video:
        raise HTTPException(status_code=404, detail=f"Video {video_id} not found")

    timeline_entries = [
        {
            "start": c.start_time,
            "end": c.end_time,
            "summary": c.summary or c.transcript[:100] if c.transcript else "",
            "objects": c.objects or [],
            "speaker": c.speaker,
            "has_ocr": bool(c.ocr_texts),
            "chunk_type": c.chunk_type,
        }
        for c in chunks
    ]

    return {
        "video_id": video_id,
        "filename": video.filename,
        "duration": video.duration_seconds,
        "total_chunks": len(chunks),
        "timeline": timeline_entries,
    }
