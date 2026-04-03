import time

from database.connection import SessionLocal
from database.crud import log_detections


class DetectionLoggerService:
    """Buffers detections in memory and flushes to PostgreSQL at a set interval.

    This avoids hammering the database on every camera frame (typically 30 FPS).
    """

    def __init__(self, session_id: int, interval_seconds: int) -> None:
        self.session_id = session_id
        self.interval = interval_seconds
        self._buffer: list[dict] = []
        self._last_flush = time.monotonic()

    def push(self, detections: list[dict]) -> None:
        """Accept a frame's detections and flush to DB if the interval has elapsed."""
        self._buffer.extend(detections)
        if time.monotonic() - self._last_flush >= self.interval:
            self._flush()

    def flush_final(self) -> None:
        """Force-flush any remaining buffered detections on app shutdown."""
        self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            self._last_flush = time.monotonic()
            return
        batch = list(self._buffer)
        self._buffer.clear()
        self._last_flush = time.monotonic()
        with SessionLocal() as db:
            log_detections(db, self.session_id, batch)
