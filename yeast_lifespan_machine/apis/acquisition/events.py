"""A tiny Server-Sent-Events bus for pushing session state to browsers.

Replaces the tkinter ``master.after(...)`` polling loops: a background task polls
session state on a ~1s tick and publishes diffs; endpoints and worker threads can
also publish one-off events (last-image-acquired, alerts, confirmation prompts).

``publish`` is safe to call from any thread — it always hops onto the captured
event loop via ``call_soon_threadsafe`` before touching subscriber queues.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional


class EventBus:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._subscribers: set[asyncio.Queue] = set()
        # Last published event of each type, replayed to new subscribers so a
        # fresh browser immediately sees current state (reconnect = re-attach).
        self._last: dict[str, dict] = {}

    # ── subscription ─────────────────────────────────────────────────
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._subscribers.add(q)
        # Replay last-known events so the new client starts in sync.
        for event in self._last.values():
            q.put_nowait(event)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    # ── publishing ───────────────────────────────────────────────────
    def publish(self, event_type: str, data: Any) -> None:
        """Publish an event (thread-safe). ``data`` must be JSON-serializable."""
        event = {"type": event_type, "data": data}
        self._loop.call_soon_threadsafe(self._fanout, event)

    def _fanout(self, event: dict) -> None:
        self._last[event["type"]] = event
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # Slow client — drop the event for it rather than block everyone.
                pass

    @staticmethod
    def format_sse(event: dict) -> str:
        return f"event: {event['type']}\ndata: {json.dumps(event['data'])}\n\n"


# ── module singleton (created in the app lifespan) ───────────────────
_bus: Optional[EventBus] = None


def init_bus(loop: asyncio.AbstractEventLoop) -> EventBus:
    global _bus
    _bus = EventBus(loop)
    return _bus


def get_bus() -> EventBus:
    if _bus is None:
        raise RuntimeError("EventBus is not initialized")
    return _bus


def close_bus() -> None:
    global _bus
    _bus = None
