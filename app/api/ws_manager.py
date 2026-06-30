"""
WebSocket connection manager. Holds the set of currently-connected dashboard
clients and broadcasts the latest `IntersectionState` to all of them at
`settings.ws_broadcast_hz`. Kept separate from the route module so it can be
unit-tested (and reused by, e.g., a future server-sent-events fallback)
without spinning up FastAPI.
"""
from __future__ import annotations

import asyncio

from fastapi import WebSocket

from app.core.logging_config import get_logger
from app.core.models import IntersectionState

logger = get_logger(__name__)


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)
        logger.info("Dashboard connected (%d active)", len(self._connections))

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)
        logger.info("Dashboard disconnected (%d active)", len(self._connections))

    async def broadcast(self, state: IntersectionState) -> None:
        if not self._connections:
            return
        payload = state.model_dump_json()
        dead: list[WebSocket] = []
        async with self._lock:
            connections = list(self._connections)
        for ws in connections:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)


manager = ConnectionManager()
