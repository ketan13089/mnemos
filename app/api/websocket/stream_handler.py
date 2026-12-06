"""
WebSocket connection manager for broadcasting processing events.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    """
    Manages WebSocket connections for real-time event broadcasting.

    Connections are grouped by video_id so processing events for a specific
    video are only sent to clients watching that video.
    """

    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, video_id: str) -> None:
        """Accept and register a WebSocket connection."""
        await websocket.accept()
        if video_id not in self._connections:
            self._connections[video_id] = []
        self._connections[video_id].append(websocket)
        logger.info(
            f"WebSocket connected",
            extra={"video_id": video_id, "total": len(self._connections[video_id])},
        )

    def disconnect(self, websocket: WebSocket, video_id: str) -> None:
        """Remove a WebSocket connection."""
        if video_id in self._connections:
            self._connections[video_id] = [
                ws for ws in self._connections[video_id] if ws != websocket
            ]
            if not self._connections[video_id]:
                del self._connections[video_id]

    async def broadcast(self, video_id: str, message: dict[str, Any]) -> None:
        """Broadcast a message to all clients watching a specific video."""
        if video_id not in self._connections:
            return

        disconnected: list[WebSocket] = []
        for websocket in self._connections[video_id]:
            try:
                await websocket.send_json(message)
            except Exception:
                disconnected.append(websocket)

        # Clean up disconnected clients
        for ws in disconnected:
            self.disconnect(ws, video_id)

    async def send_processing_update(
        self,
        video_id: str,
        event_type: str,
        data: dict[str, Any],
    ) -> None:
        """Send a structured processing update event."""
        await self.broadcast(video_id, {
            "type": event_type,
            "video_id": video_id,
            "data": data,
        })

    @property
    def active_connections(self) -> int:
        """Total number of active connections."""
        return sum(len(conns) for conns in self._connections.values())
