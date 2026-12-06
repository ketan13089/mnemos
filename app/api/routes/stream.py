"""
WebSocket streaming endpoints for real-time processing updates.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.websocket.stream_handler import ConnectionManager

router = APIRouter()
logger = logging.getLogger(__name__)

manager = ConnectionManager()


@router.websocket("/ws/processing/{video_id}")
async def processing_stream(websocket: WebSocket, video_id: str) -> None:
    """
    WebSocket endpoint for real-time processing status updates.

    Clients connect here to receive live updates as frames are processed,
    including detected objects, transcript updates, and chunk creation.
    """
    await manager.connect(websocket, video_id)
    try:
        while True:
            # Keep connection alive; actual messages sent from pipeline
            data = await websocket.receive_text()
            # Echo back as acknowledgment
            await websocket.send_json({"type": "ack", "data": data})
    except WebSocketDisconnect:
        manager.disconnect(websocket, video_id)
        logger.info(f"Client disconnected from video {video_id}")


@router.websocket("/ws/query")
async def query_stream(websocket: WebSocket) -> None:
    """
    WebSocket endpoint for streaming RAG query responses.

    Supports real-time token-by-token LLM response streaming.
    """
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            request = json.loads(data)

            question = request.get("question", "")
            video_id = request.get("video_id")

            if not question:
                await websocket.send_json({"type": "error", "message": "No question provided"})
                continue

            # Retrieve and stream answer
            from app.dependencies import get_ollama_client, get_retriever
            from app.services.llm.prompt_templates import (
                RAG_SYSTEM_PROMPT,
                RAG_USER_TEMPLATE,
                format_context_for_rag,
            )

            retriever = get_retriever()
            ollama = get_ollama_client()

            # Retrieve context
            retrieval = await retriever.retrieve(
                query=question, video_id=video_id, search_type="hybrid"
            )

            if not retrieval.results:
                await websocket.send_json({
                    "type": "answer",
                    "content": "I don't have enough information from the video to answer that.",
                    "done": True,
                })
                continue

            context_chunks = [
                {
                    "start_time": r.metadata.get("start_time", 0),
                    "end_time": r.metadata.get("end_time", 0),
                    "transcript": r.text,
                    "caption": r.metadata.get("caption", ""),
                    "objects": r.metadata.get("objects", ""),
                    "ocr_texts": r.metadata.get("ocr_texts", ""),
                    "speaker": r.metadata.get("speaker", ""),
                    "summary": r.metadata.get("summary", ""),
                }
                for r in retrieval.results
            ]

            context = format_context_for_rag(context_chunks)
            prompt = RAG_USER_TEMPLATE.format(context=context, question=question)

            # Stream LLM response
            await websocket.send_json({"type": "stream_start"})
            async for token in ollama.generate_stream(prompt, RAG_SYSTEM_PROMPT):
                await websocket.send_json({"type": "token", "content": token})
            await websocket.send_json({"type": "stream_end", "done": True})

    except WebSocketDisconnect:
        logger.info("Query WebSocket client disconnected")
