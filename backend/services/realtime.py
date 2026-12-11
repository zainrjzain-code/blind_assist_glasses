"""Real-time WebSocket hub for pushing lightweight audio-ready events to Android clients."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Set

from fastapi import WebSocket

log = logging.getLogger("BlindAssistRealtimeHub")


class SessionRealtimeHub:
    """Manages active mobile WebSocket connections grouped by `session_id`."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._sessions: Dict[str, Set[WebSocket]] = {}

    async def connect(self, session_id: str, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._sessions.setdefault(session_id, set()).add(ws)
        log.info("Mobile client connected to session '%s' (total=%d)", session_id, self.client_count(session_id))

    async def disconnect(self, session_id: str, ws: WebSocket) -> None:
        async with self._lock:
            conns = self._sessions.get(session_id)
            if conns:
                conns.discard(ws)
                if not conns:
                    self._sessions.pop(session_id, None)
        log.info("Mobile client disconnected from session '%s'", session_id)

    def client_count(self, session_id: str) -> int:
        return len(self._sessions.get(session_id, ()))

    def total_clients(self) -> int:
        return sum(len(s) for s in self._sessions.values())

    async def broadcast(self, session_id: str, payload: Dict[str, Any]) -> int:
        """Broadcast a small JSON notification to all connected mobile clients in `session_id`."""
        async with self._lock:
            targets = list(self._sessions.get(session_id, ()))
        if not targets:
            return 0

        delivered = 0
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
                delivered += 1
            except Exception:
                dead.append(ws)

        if dead:
            async with self._lock:
                conns = self._sessions.get(session_id)
                if conns:
                    for ws in dead:
                        conns.discard(ws)
                    if not conns:
                        self._sessions.pop(session_id, None)
        return delivered
