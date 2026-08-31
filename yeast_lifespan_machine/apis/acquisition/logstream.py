"""Capture LifespanLogger output and stream it to the web UI.

The tkinter GUI shows the instrument console in the terminal — that's just
``LifespanLogger`` (a wrapper around ``multiprocessing.get_logger()``) writing to
stderr. Here we attach a logging handler to the same logger that (a) keeps the
last N formatted lines in a ring buffer for initial page load and (b) publishes
each new line over the SSE bus as a ``log`` event for live tailing.

Only the main process's logger is captured (child processes — camera, etc. — log
in their own process), which is the bulk of what the terminal normally shows: the
run loop, scope dispatch, and experiment messages.
"""

from __future__ import annotations

import datetime as dt
import logging
import multiprocessing as mp
import threading
from collections import deque
from typing import Optional


class _Formatter(logging.Formatter):
    converter = dt.datetime.fromtimestamp

    def formatTime(self, record, datefmt=None):
        ct = self.converter(record.created)
        return ct.strftime("%H:%M:%S.") + "%03d" % record.msecs


class LogRingBuffer:
    """Thread-safe ring of the most recent formatted log lines, each with a seq."""

    def __init__(self, maxlen: int = 500) -> None:
        self._lock = threading.Lock()
        self._lines: "deque[dict]" = deque(maxlen=maxlen)
        self._seq = 0

    def append(self, level: str, text: str) -> dict:
        with self._lock:
            self._seq += 1
            entry = {"seq": self._seq, "level": level, "text": text}
            self._lines.append(entry)
            return entry

    def since(self, after_seq: int = 0) -> list[dict]:
        with self._lock:
            return [e for e in self._lines if e["seq"] > after_seq]


class _SSELogHandler(logging.Handler):
    """Formats records into the ring buffer and publishes them over SSE."""

    def __init__(self, buffer: LogRingBuffer) -> None:
        super().__init__()
        self._buffer = buffer
        self.setFormatter(_Formatter(fmt="%(asctime)s %(levelname)-8s %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record)
        except Exception:  # noqa: BLE001 — never let logging break the app
            return
        entry = self._buffer.append(record.levelname, text)
        # Publish live (best-effort; the bus may not be up yet during startup).
        try:
            from .events import get_bus

            get_bus().publish("log", entry)
        except Exception:  # noqa: BLE001
            pass


# ── module singletons ────────────────────────────────────────────────
_buffer: Optional[LogRingBuffer] = None
_handler: Optional[_SSELogHandler] = None


def install_log_capture(level: int = 25) -> LogRingBuffer:
    """Attach the capture handler to the multiprocessing logger (idempotent).

    Default level 25 == LifespanLogger.PRINT ("MESSAGES"): the operator-facing
    messages + warnings + errors, matching a readable console (DEBUG would flood).
    """
    global _buffer, _handler
    if _buffer is None:
        _buffer = LogRingBuffer()
    logger = mp.get_logger()
    if _handler is None:
        _handler = _SSELogHandler(_buffer)
        logger.addHandler(_handler)
    logger.setLevel(level)
    return _buffer


def get_log_buffer() -> LogRingBuffer:
    if _buffer is None:
        return install_log_capture()
    return _buffer
